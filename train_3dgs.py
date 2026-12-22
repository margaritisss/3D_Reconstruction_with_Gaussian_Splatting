"""Fit a 3D Gaussian scene to DA3's processed RGB views with fixed cameras."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F
from gsplat import DefaultStrategy, export_splats, rasterization


def _initialize(points, colors, limit, rng, device):
    xyz, rgb = np.asarray(points), np.asarray(colors)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != rgb.shape:
        raise ValueError("Expected matching N x 3 points and RGB colors.")
    if not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        raise ValueError("Remove nonfinite points and colors before training.")
    if limit is not None and len(xyz) > limit:
        indices = rng.choice(len(xyz), limit, replace=False)
        xyz, rgb = xyz[indices], rgb[indices]
    if len(xyz) < 4 or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Provide at least four points and RGB values in [0, 1].")

    # Use local spacing for splat size and robust scene radius for the position LR.
    radius = float(np.percentile(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1), 90))
    if radius <= 0:
        raise ValueError("Degenerate point cloud.")
    distances = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    sizes = np.sqrt(np.mean(distances**2, axis=1)).clip(radius * 1e-5, radius * .05)
    n = len(xyz)
    params = nn.ParameterDict({
        "means": nn.Parameter(torch.tensor(xyz, dtype=torch.float32)),
        "scales": nn.Parameter(torch.tensor(sizes, dtype=torch.float32).log()[:, None].repeat(1, 3)),
        "quats": nn.Parameter(torch.tensor([1., 0., 0., 0.]).repeat(n, 1)),
        "opacities": nn.Parameter(torch.full((n,), 0.1).logit()),
        "sh0": nn.Parameter((torch.tensor(rgb, dtype=torch.float32)[:, None] - .5) / .2820947918),
        "shN": nn.Parameter(torch.zeros(n, 3, 3)),  # degree-one view dependence
    })
    return params.to(device), radius


def _ssim(x, y):
    # Local RGB statistics in 11 x 11 windows.
    def avg(t):
        return F.avg_pool2d(t.movedim(-1, 1), 11, stride=1, padding=5, count_include_pad=False)

    a, b = avg(x), avg(y)
    cov = avg(x * y) - a * b
    var = avg(x.square() + y.square()) - a.square() - b.square()
    return (((2*a*b + .01**2) * (2*cov + .03**2)) /
            ((a.square() + b.square() + .01**2) * (var + .03**2))).mean()


def train_3dgs(points, colors, prediction, output_dir, *, steps=1500,
               max_initial_points=100_000, seed=42):
    """Train on cleaned world points and [0,1] colors from the same DA3 prediction."""
    if not torch.cuda.is_available():
        raise RuntimeError("3DGS training needs CUDA and a compatible gsplat installation.")
    if steps < 1:
        raise ValueError("steps must be positive.")
    device = "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    images = torch.tensor(prediction.processed_images, device=device, dtype=torch.float32) / 255
    n, h, w, channels = images.shape
    K = torch.tensor(prediction.intrinsics, device=device, dtype=torch.float32)
    views = torch.tensor(prediction.extrinsics, device=device, dtype=torch.float32)
    if views.shape == (n, 3, 4):
        views = torch.cat([views, torch.eye(4, device=device)[None, 3:].expand(n, -1, -1)], dim=1)
    if not n or channels != 3 or views.shape != (n, 4, 4) or K.shape != (n, 3, 3):
        raise ValueError("Expected one world-to-camera matrix and intrinsic matrix per RGB view.")

    params, radius = _initialize(points, colors, max_initial_points, rng, device)
    rates = dict(means=.00016 * radius, scales=.005, quats=.001,
                 opacities=.05, sh0=.0025, shN=.000125)
    opts = {key: torch.optim.Adam([p], lr=rates[key], eps=1e-15) for key, p in params.items()}
    schedule = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=.01 ** (1 / steps))
    strategy = DefaultStrategy(refine_start_iter=100, refine_stop_iter=int(.75 * steps))
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=radius)

    def render(i):
        rgb, _, info = rasterization(
            means=params["means"], quats=params["quats"], scales=params["scales"].exp(),
            opacities=params["opacities"].sigmoid(),
            colors=torch.cat([params["sh0"], params["shN"]], dim=1), sh_degree=1,
            viewmats=views[i:i+1], Ks=K[i:i+1], width=w, height=h, packed=False,
        )
        return rgb, info

    @torch.no_grad()
    def evaluate():
        renders = torch.cat([render(i)[0] for i in range(n)]).clamp(0, 1)
        mse = (renders - images).square().mean(dim=(1, 2, 3))
        return renders, float((-10 * mse.clamp_min(1e-12).log10()).mean())

    before, initial_psnr = evaluate()
    initial_count = len(params["means"])
    for step in range(1, steps + 1):
        if (step - 1) % n == 0:
            order = rng.permutation(n)
        i = int(order[(step - 1) % n])
        target = images[i:i+1]
        rgb, info = render(i)
        strategy.step_pre_backward(params, opts, state, step, info)
        loss = .8 * F.l1_loss(rgb, target) + .2 * (1 - _ssim(rgb, target))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss.backward()
        for opt in opts.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        schedule.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 100 == 0 or step == steps:
            print(f"Step {step}/{steps}  loss {loss.item():.4f}  Gaussians {len(params['means']):,}")

    after, final_psnr = evaluate()
    comparison = torch.cat([images, before, after], dim=2).reshape(n*h, 3*w, 3)
    Image.fromarray((comparison * 255).round().byte().cpu().numpy()).save(out / "comparison.png")
    with torch.no_grad():
        params["quats"].copy_(F.normalize(params["quats"], dim=-1))
        export_splats(**params, format="ply", save_to=str(out / "optimized.ply"))
    metrics = dict(steps=steps, seed=seed, views=n, cleaned_points=len(points),
                   initial_gaussians=initial_count, final_gaussians=len(params["means"]),
                   initial_train_psnr_db=initial_psnr, final_train_psnr_db=final_psnr)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics
