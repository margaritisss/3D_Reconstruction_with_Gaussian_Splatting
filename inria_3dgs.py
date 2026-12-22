"""DA3 input adapter and launcher for the unmodified Graphdeco 3DGS repository."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent / "third_party" / "gaussian-splatting"


def export_scene(prediction, points, colors, directory, max_points=100_000, seed=42):
    """Export processed RGB, world-to-camera poses and a sample of the same cleaned cloud."""
    root = Path(directory).resolve()
    sparse = root / "sparse" / "0"
    images = np.asarray(prediction.processed_images)
    K, poses = map(np.asarray, (prediction.intrinsics, prediction.extrinsics))
    n, h, w, channels = images.shape
    if n < 2 or channels != 3 or images.dtype != np.uint8:
        raise ValueError("Expected at least two DA3 uint8 RGB views.")
    if K.shape != (n, 3, 3) or poses.shape not in ((n, 3, 4), (n, 4, 4)):
        raise ValueError("Expected matching DA3 intrinsics and world-to-camera poses.")
    if not np.isfinite(K).all() or not np.isfinite(poses).all():
        raise ValueError("Nonfinite camera parameters.")
    # Graphdeco derives symmetric fields of view from fx and fy.
    if not np.allclose(K[:, :2, 2], [w / 2, h / 2], atol=.51):
        raise ValueError("The reference renderer requires centered principal points.")
    if any(sparse.glob("*.bin")):
        raise ValueError("Use a separate export folder without binary COLMAP cameras.")

    xyz, rgb = np.asarray(points), np.asarray(colors)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
        raise ValueError("Expected matching N x 3 points and colors.")
    if max_points is not None and len(xyz) > max_points:
        ids = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[ids], rgb[ids]
    if len(xyz) < 4 or not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        raise ValueError("Need at least four finite colored points.")
    if rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Expected cleaned RGB in [0, 1].")
    vertices = np.zeros(len(xyz), dtype=[(k, 'f4') for k in ('x','y','z','nx','ny','nz')]
                        + [(k, 'u1') for k in ('red','green','blue')])
    for key, values in zip(('x','y','z'), xyz.T):
        vertices[key] = values
    for key, values in zip(('red','green','blue'), rgb.T):
        vertices[key] = np.rint(values * 255)

    sparse.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    PlyData([PlyElement.describe(vertices, 'vertex')]).write(str(sparse / 'points3D.ply'))
    with (sparse / "cameras.txt").open("w") as cameras, (sparse / "images.txt").open("w") as views:
        for i, (image, k, pose) in enumerate(zip(images, K, poses), 1):
            name = f"{i:06d}.png"
            Image.fromarray(image).save(root / "images" / name)
            print(i, "PINHOLE", w, h, k[0,0], k[1,1], k[0,2], k[1,2], file=cameras)
            # COLMAP stores scalar-first quaternions and an empty second line for no tracks.
            quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
            print(i, *quat, *pose[:3, 3], i, name, file=views)
            print(file=views)
    print(f"Exported {n} views and {len(xyz):,} cleaned points to {root}")
    return root


def train(scene, output, iterations=30_000):
    """Run the authors' training script with its own optimization defaults."""
    output = Path(output).resolve()
    if iterations < 1:
        raise ValueError("iterations must be positive")
    subprocess.run([sys.executable, str(REPO / "train.py"), "-s", str(Path(scene).resolve()),
                    "-m", str(output), "--disable_viewer", "--iterations", str(iterations),
                    "--test_iterations", str(iterations)], check=True)
    return output / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"


def render(output, iterations=30_000):
    """Render the saved Gaussians at the training cameras using the authors' renderer."""
    output = Path(output).resolve()
    subprocess.run([sys.executable, str(REPO / "render.py"), "-m", str(output),
                    "--iteration", str(iterations), "--skip_test"], check=True)
    return output / "train" / f"ours_{iterations}"


def training_psnr(views_dir):
    """Mean per-image PSNR in dB from the saved 8-bit render.py output pairs."""
    root = Path(views_dir)
    targets = sorted((root / "gt").glob("*.png"))
    if not targets:
        raise ValueError(f"No training images in {root / 'gt'}")
    scores = []
    for path in targets:
        with Image.open(path) as gt, Image.open(root / "renders" / path.name) as render:
            diff = np.asarray(gt, dtype=np.float64) - np.asarray(render, dtype=np.float64)
            mse = np.mean(diff ** 2)
            scores.append(10 * np.log10(255 ** 2 / mse) if mse else np.inf)
    return float(np.mean(scores))
