# 3D reconstruction with Depth Anything 3 and Gaussian Splatting

Reconstruct a scene from overlapping RGB photographs and train 3D Gaussians from a cleaned point cloud. [Depth Anything 3 (DA3)](https://github.com/ByteDance-Seed/Depth-Anything-3) estimates depth and camera parameters. The [original INRIA trainer](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) optimizes the Gaussians against the photographs.

![Example reconstruction of the mouse scene](assets/mouse_gs.png)

## Choose a workflow

Start with the setup cells in [main.ipynb](main.ipynb). For the original INRIA implementation, **run sections 1–4.1, then jump to section 7**.

| Goal | Notebook sections | Main output under `results/<scene>/` |
| --- | --- | --- |
| Train with the original INRIA code | 1–4.1 → 7 | `inria_<cleaner>/model/point_cloud/iteration_30000/point_cloud.ply` |
| Export DA3 predictions directly | 1–2 → 5 | `scene.glb`, `gs_ply/0000.ply`, `gs_video/` |
| Compare with the custom gsplat trainer | 1–4.1 → 6 | `optimized_<cleaner>/optimized.ply`, `comparison.png`, `metrics.json` |

Section 5 runs a separate DA3 prediction on the images. Sections 6 and 7 use the cleaned geometry from section 4.1. You can run either trainer independently.

## Installation

The tested training setup used Linux, Python 3.12, PyTorch 2.9.1 and an NVIDIA A100. Building the CUDA extensions requires a compatible CUDA toolkit with `nvcc`, a C++ compiler and Python development headers. Run the commands from the project root. Adjust `CUDA_HOME` to your installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install ninja plyfile pillow tqdm
python -m pip install "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
python -m pip install --no-build-isolation gsplat==1.5.2
```

The notebook loads `depth-anything/DA3NESTED-GIANT-LARGE` on first use. Allow space for the downloaded weights and keep the notebook kernel in the same environment.

### Install the original INRIA trainer for section 7

The commands below check out the tested revision and build only the training extensions. The compiler flag provides the integer types required by the rasterizer with CUDA 12.9.

```bash
repo=third_party/gaussian-splatting
git clone https://github.com/graphdeco-inria/gaussian-splatting.git "$repo"
git -C "$repo" checkout --detach 54c035f7834b564019656c3e3fcc3646292f727d
git -C "$repo" submodule update --init --recursive \
    submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim

MAX_JOBS=4 NVCC_PREPEND_FLAGS="--pre-include cstdint" \
    python -m pip install --no-build-isolation \
    "$repo/submodules/diff-gaussian-rasterization" \
    "$repo/submodules/simple-knn" "$repo/submodules/fused-ssim"
```

Review the [INRIA license](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/LICENSE.md) before using or distributing the upstream software.

## Reconstruct a scene

1. Place overlapping photos directly in a directory such as `data/south-building/`. For a video, first extract frames with `extract_frames_from_video` in [functions.py](functions.py).
2. Launch `jupyter notebook main.ipynb` and set `paths = hf.setup_paths("south-building")` to match your directory.
3. Run sections 1–4. DA3 estimates depth, confidence, intrinsics and world-to-camera poses. The notebook back-projects pixels above the confidence threshold and merges the resulting points in world coordinates.
4. In section 4.1, run the SciPy or Open3D cleaner. Both reject isolated points using neighbor distances. Select the same `cleaner` in section 7. The default is `"scipy"`.
5. Run section 7 to export the scene, train for 30,000 iterations and render the saved model. Choose a new run directory to preserve an earlier run.

[The INRIA adapter](inria_3dgs.py) pairs the processed RGB images with their DA3 camera matrices and samples up to 100,000 cleaned points without replacement using seed 42. It writes COLMAP-format camera files and a colored PLY. No separate COLMAP reconstruction is required. Keep all inputs from the same prediction. The reference renderer assumes centered principal points.

The authors' `train.py` optimizes Gaussian positions, scales, rotations, opacities and appearance. Their `render.py` reloads the model. Compare the reference PNGs in `model/train/ours_30000/gt/` with the images in `model/train/ours_30000/renders/`.

If GPU memory is tight, finish exporting the scene first. After restarting the kernel, you can train from the exported scene without loading DA3 again.

```python
from pathlib import Path
import inria_3dgs as inria

run = Path("results/south-building/inria_scipy")
ply = inria.train(run / "scene", run / "model")
views = inria.render(run / "model")
print(ply, inria.training_psnr(views))
```

## Example result

A South Building run used 128 images resized to 392 × 294 and the SciPy cleaner. This resolution was chosen to fit available GPU memory and differs from the notebook default.

| Initial Gaussians | Iterations | Final Gaussians | Mean training PSNR |
| ---: | ---: | ---: | ---: |
| 100,000 | 30,000 | 387,258 | 25.44 dB |

PSNR was computed over all 128 training views from the saved PNGs. Evaluating novel views requires a separate set of images.

## Repository contents

| File | Purpose |
| --- | --- |
| [main.ipynb](main.ipynb) | Run reconstruction, training and rendering |
| [functions.py](functions.py) | Load DA3, back-project depth, clean point clouds and export predictions |
| [helper_functions.py](helper_functions.py) | Manage scene paths, visualization and point cloud I/O |
| [inria_3dgs.py](inria_3dgs.py) | Export the scene, launch INRIA scripts and measure training PSNR |
| [train_3dgs.py](train_3dgs.py) | Optional custom gsplat optimizer for section 6 |
| [tests/test_inria_export.py](tests/test_inria_export.py) | Check camera conversion and point/color correspondence on CPU |

Run the adapter tests with `python -m unittest discover -s tests`.

[.gitignore](.gitignore) keeps local datasets, training outputs, downloaded weights, environments and the INRIA checkout out of Git. Section 4 also writes `mouse.ply`, `mouse_open3d.ply` and `mouse_scipy.ply` in the project root regardless of scene name. These local exports can be overwritten when switching scenes.
