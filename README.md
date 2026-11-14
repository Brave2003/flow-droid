# Flow-Droid

### Uncertainty-Aware Dynamic Gaussian Mapping with Motion Support

**RGB-D reconstruction of static backgrounds and moving objects, without external semantic masks.**

[Getting started](#getting-started) · [Run](#run) · [Results](#results) · [Evaluation](#evaluation) · [Acknowledgements](#acknowledgements)

![Flow-Droid reconstruction comparisons](media/flow-droid-reconstruction.png)

Reconstruction at selected training keyframes, with identical image crops across methods. The examples show foreground appearance, not held-out novel-view performance; each method uses its own estimated cameras.

## Overview

Flow-Droid combines uncertainty-aware tracking with a static–dynamic Gaussian map. Its **Motion Support** module uses measured depth and optical flow to detect reliable nonrigid evidence, carries that evidence across valid temporal correspondences, and fuses it with uncertainty to guide map assignments.

- **Geometry-guided tracking:** anchored pose initialization and conflict-weighted local bundle adjustment supply camera poses and uncertainty.
- **Uncertainty and Motion Support:** motion evidence can remove pixels from the static candidates; invalid evidence remains unknown rather than becoming an automatic dynamic label.
- **Temporal coverage:** additional observations between tracking keyframes capture foreground changes that camera-based keyframe selection can miss.
- **Dynamic Gaussian mapping:** static and time-varying Gaussians are fitted together, followed by refinement with camera poses fixed.

The tracker and uncertainty estimator build on DROID-W; the temporal Gaussian representation and mapping losses build on Flow4DGS-SLAM. Our changes concern motion-supported observation assignment, temporal coverage, and their integration. The main method does not require YOLO masks, but it does use pretrained tracking, feature, and flow models. Processing is incremental, not real-time.

## Getting started

### Clone

```bash
git clone --recursive https://github.com/Brave2003/flow-droid.git
cd flow-droid
git submodule update --init --recursive
conda create -n flow-droid python=3.10
conda activate flow-droid
```

### Dependencies

Use Linux, an NVIDIA GPU, and a CUDA toolkit compatible with your PyTorch build. Install matching PyTorch/torchvision, `torch-scatter`, and `xformers` packages before building the local extensions. The [DROID-W installation guide](https://github.com/MoyangLi00/DROID-W#installation) describes the inherited CUDA 11.8 / PyTorch 2.1 stack for compatible GPUs; it is **not** a Blackwell installation recipe.

**RTX 5090:** the experiments ran on this GPU, but this checkout is not a self-contained export of that machine's environment. In particular, `setup.py` still lists legacy CUDA architecture targets through `sm_86`. The old toolkit and target list must not be assumed to support a fresh 5090 build. A matching modern toolchain and compatible native extensions are required; no tested 5090 environment lockfile is included.

With the compatible PyTorch/CUDA environment active:

```bash
python -m pip install numpy==1.26.3 pyyaml colorama
python -m pip install -r requirements.txt
python -m pip install -e thirdparty/lietorch --no-build-isolation
python -m pip install -e thirdparty/diff-gaussian-rasterization-w-pose --no-build-isolation
python -m pip install -e thirdparty/simple-knn --no-build-isolation
python -m pip install -e . --no-build-isolation
```

The mapping backend also requires [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) for KNN. Install it against the same PyTorch/CUDA toolchain. Configurations that load Metric3D additionally need its compatible MMCV dependencies; see the upstream tracker guide. Do not replace the pose-aware rasterizer with an unrelated rasterizer package.

Check the core native imports before launching a sequence:

```bash
python -c "import torch, droid_backends, lietorch, simple_knn, diff_gaussian_rasterization; from pytorch3d.ops import knn_points; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available())"
```

### Pretrained models

| Model | Location / configuration | Source |
|---|---|---|
| DROID tracking weights | `pretrained/droid.pth`; `tracking.pretrained` | [DROID-W download](https://drive.google.com/file/d/1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh/view) |
| RAFT flow weights | `pretrained/raft-things.pth`; `mapping.flow4d.raft_weights` | [Flow4DGS-SLAM model instructions](https://github.com/wangys16/Flow4DGS-SLAM#2pretrained-models) |
| Feature/depth models | Selected by `mono_prior` | [DROID-W](https://github.com/MoyangLi00/DROID-W) |

Weights are not included in this repository. Prepare any model downloads required by the selected configuration before an offline run. YOLO weights are not required by the main uncertainty + Motion Support configuration.

### Datasets

Use the official [Bonn RGB-D Dynamic](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html) and [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) datasets. The manuscript evaluates nine Bonn and six TUM sequences.

The inherited download scripts are available, but their sequence lists are not the manuscript's exact benchmark selection:

```bash
bash scripts_downloading/download_bonn.sh
bash scripts_downloading/download_tum.sh
```

Dataset paths in the research configurations are machine-specific. Use a local override as shown below rather than reusing an archived output directory.

## Run

Run all commands from the repository root. Create `configs/flow_droid/local_sitting_rpy.yaml` with:

```yaml
inherit_from: configs/flow_droid/sitting_motion_20261103/freiburg3_sitting_rpy.yaml
data:
  input_folder: ./datasets/TUM_RGBD/rgbd_dataset_freiburg3_sitting_rpy
  output: ./Outputs/motion_support
# Logical device after CUDA_VISIBLE_DEVICES is applied.
device: cuda:0
mapping:
  flow4d:
    device: cuda:0
```

Then launch with a fresh output path:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --config configs/flow_droid/local_sitting_rpy.yaml \
  --seed 43 --output ./Outputs/sitting_rpy_motion
```

The supplied parent configuration enables:

```yaml
mapping:
  enable: true
  backend: flow4d
  flow4d:
    nonrigid_evidence: true
    temporal_motion_support: true
    temporal_model: gmm
    refine_iterations: 4500
```

`run.py` performs tracking, incremental mapping, and automatic final map refinement. A separate refinement process is not needed. The scene name is appended to `--output`; always use a new directory. The original `configs/Dynamic/` profiles are inherited tracker configurations, not substitutes for the Flow-Droid mapping profile.

See [the execution guide](README_EXECUTION.md) for output files, all-frame evaluation, and configuration ownership.

## Results

Current manuscript reconstruction results, evaluated on all input frames including mapping views. PSNR uses valid measured-depth pixels and positive reference RGB channels; SSIM and LPIPS use full images. Each dataset mean weights its sequences equally.

| Dataset | Sequences | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Bonn | 9 | 33.09 | 0.925 | 0.111 |
| TUM RGB-D | 6 | 30.23 | 0.895 | 0.096 |

These are the manuscript's final system results, not the separate fixed-trajectory mask-source replay. Published cross-method comparisons use their stated source protocols. Historical U-only runs use their own estimated trajectories and are not a fixed-pose ablation. The method's main measured gains concern reconstruction, not improved camera localization.

The [archived motion-support experiment record](docs/experiments/motion-support-5090-20261104.md) retains per-sequence provenance and older non-training-view comparisons. Its evaluation pools must not be interchanged with the all-frame values above. Large datasets, weights, and run artifacts are not distributed through Git.

## Evaluation

Evaluate the saved final map on the full input sequence without further optimization:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_full_sequence.py \
  --checkpoint Outputs/sitting_rpy_motion/freiburg3_sitting_rpy/flow4d/flow4d_map.pt \
  --source-run Outputs/sitting_rpy_motion/freiburg3_sitting_rpy \
  --output Outputs/sitting_rpy_motion/freiburg3_sitting_rpy/evaluation_full \
  --device cuda:0 --pose-source source
```

Keep the source run's `cfg.yaml`, input data, and `traj/est_poses_full.txt`. Do not use a populated evaluation output directory. Distinguish all-frame reconstruction from non-training-frame evaluation, and fixed-scale SE(3) ATE from scale-aligned Sim(3) ATE.

## Repository guide
The repository maintains two branches:

- [`main`](https://github.com/Brave2003/flow-droid/tree/main): final integrated Flow-Droid application, configuration profiles, native dependency pins, and regression tests.
- [`experiments`](https://github.com/Brave2003/flow-droid/tree/experiments): the same application plus experiment launchers, evaluation/collection tools, and source-provenance records.

Use `main` to run the method. Use `experiments` to inspect or rerun the recorded studies after setting up their documented local data, weights, and baseline dependencies. Datasets, model weights, and generated run outputs are not stored in either branch.


| Path | Purpose |
|---|---|
| `run.py` | Tracking and mapping entry point |
| `configs/flow_droid/` | Flow-Droid configurations and research variants |
| `src/flow_droid/` | Geometry, mapping, motion support, and evaluation |
| `scripts/evaluate_full_sequence.py` | All-frame evaluation of saved maps |
| `tests/` | Component and regression checks |
| `docs/experiments/` | Experiment records and protocol details |
| `thirdparty/` | Upstream native extensions and model dependencies |

Historical configurations and experiment scripts remain available for provenance. They are not all recommended defaults. Uncommitted local experiments are not part of a published revision.

## Acknowledgements

Flow-Droid builds on [DROID-W](https://github.com/MoyangLi00/DROID-W), [Flow4DGS-SLAM](https://github.com/wangys16/Flow4DGS-SLAM), and their dependencies, including DROID-SLAM, WildGS-SLAM, RAFT, and Gaussian splatting. We retain upstream copyright and license notices. Backend source provenance and compatibility changes are recorded in [SOURCE.md](src/flow_droid/mapping/reference/SOURCE.md).

The repository retains its [Apache-2.0 license](LICENSE). Third-party components remain subject to their respective licenses; the root license does not replace them.

## Citation

Flow-Droid's manuscript title is **Flow-Droid: Uncertainty-Aware Dynamic Gaussian Mapping with Motion Support**. This README does not claim a publication venue or DOI for it. For software attribution, link to this repository and record the commit used. Please also cite the underlying methods when using their contributions:

```bibtex
@inproceedings{li2026droidw,
  title={DROID-SLAM in the Wild},
  author={Li, Moyang and Zhu, Zihan and Pollefeys, Marc and Barath, Daniel},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

@article{wang2026flow4dgs,
  title={Flow4DGS-SLAM: Optical Flow-Guided 4D Gaussian Splatting SLAM},
  author={Wang, Yunsong and Lee, Gim Hee},
  journal={arXiv preprint arXiv:2604.22339},
  year={2026}
}
```

## Contact

For Flow-Droid questions and reproducibility reports, use [this repository's issues](https://github.com/Brave2003/flow-droid/issues). Include the commit, configuration, GPU/CUDA/PyTorch versions, and relevant error log. Do not include private dataset paths or credentials.
