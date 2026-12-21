# PanoWorld: A Generative Spatial World Model for Consistent Whole-House Panorama Synthesis

<p align="center">
  <strong>Jinrang Jia, Zhenjia Li, Yijiang Hu, Yifeng Shi</strong>
</p>

<p align="center">
  <strong>Ke Holdings Inc.</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.17916"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2605.17916-b31b1b.svg"></a>
  <a href="https://jjrcn.github.io/PanoWorld-project-home/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-2f80ed.svg"></a>
  <a href="https://huggingface.co/JiaJinrang/PanoWorld/tree/main"><img alt="Model" src="https://img.shields.io/badge/Model-HuggingFace-f97316.svg"></a>
  <a href="https://huggingface.co/datasets/JiaJinrang/PanoWorld"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-HuggingFace-10b981.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
</p>

## News

> **[PanoWorld 2.0 is out! ↗](https://jjrcn.github.io/PanoWorld-2.0/)** · `2026-12-16`
>
> PanoWorld 2.0 closes the **reconstruction → generation → reconstruction** loop. **PanoWorld-Inverse** improves 3D scene understanding and reconstruction by jointly recovering renderable 3D Gaussians and explicit scene structure from sparse panoramas.

- **[Panova 1.0 is now available! ↗](https://fyting.github.io/Panova-1.0/)** Our panorama foundation model generates 360° images at **native 8K resolution**.
- **PanoWorld++ is in development.** We’re using Panova to improve PanoWorld’s panorama generator. Stay tuned!
- `Coming soon`: Processed RealSee3D training data.
- `2026-12-21`: Released the [processed 3D-FRONT training data](https://huggingface.co/datasets/JiaJinrang/PanoWorld/tree/main/training_data/3D-FRONT) for PanoWorld-LRM and the 2D Generator on Hugging Face.

<details>
<summary>Earlier updates</summary>

- `2026-08-04`: Released the PanoWorld-v1.0 codebase, including PanoWorld-LRM training/inference, PanoWorld 2D Generator LoRA training/inference, and end-to-end progressive PanoWorld inference.
- `2026-08-04`: Added one-command scripts, a unified environment, demo manifests under `data_list/`, sample assets under `examples/`, and a lightweight WebGL panorama viewer.
- `2026-08-04`: Released the PanoWorld 2D Generator LoRA checkpoint on Hugging Face under `model_ckpt/pytorch_lora_weights.safetensors`.
- `2026-07-20`: PanoWorld has been **conditionally accepted as a Conference Paper to SIGGRAPH Asia 2026**. 🎉🎉🎉
- `2026-05-25`: Open-sourced the PanoWorld-LRM inference code, `1024x512` and `2048x1024` checkpoints, and RealSee3D evaluation data.
- `2026-05-19`: Paper released and project page launched.

</details>

## Overview

PanoWorld generates consistent whole-house 360-degree panoramas from floorplan-guided viewpoints and a style reference. The pipeline couples high-fidelity 2D panorama generation with an explicit renderable 3DGS memory state reconstructed by PanoWorld-LRM.

<p align="center">
  <img src="assets/panoworld.png" alt="PanoWorld main figure" width="95%">
</p>

## What Is Included

- **PanoWorld-LRM inference**: multi-view panoramic LRM reconstruction and 3DGS export.
- **PanoWorld-LRM training**: DDP training code with image, perceptual, opacity, and position-depth supervision.
- **PanoWorld 2D Generator training/inference**: LoRA training and native Diffusers inference based on Qwen-Image-Edit.
- **Full PanoWorld inference**: progressive multi-node generation using LRM renders plus the 2D Generator in one Python pipeline.

## Installation

```bash
git clone https://github.com/jjrCN/PanoWorld.git
cd PanoWorld
pip install -r requirements.txt
```

The whole repository uses one environment for PanoWorld-LRM and the 2D Generator. The fixed `requirements.txt` has been validated with Python 3.10, CUDA 12.1, and NVIDIA H200/A100-class GPUs.

## Checkpoints

From the repository root, download all released checkpoints from [JiaJinrang/PanoWorld](https://huggingface.co/JiaJinrang/PanoWorld) into `model_ckpt/` (about 68.7 GB for a fresh install):

```bash
bash scripts/download_weights.sh
```

To save disk space, choose **one** of these alternatives instead:

| Use case | Command | Fresh download |
| --- | --- | ---: |
| LRM inference at 1024x512 | `bash scripts/download_weights.sh lrm-1024` | 5.0 GB |
| LRM inference at 2048x1024 | `bash scripts/download_weights.sh lrm-2048` | 5.0 GB |
| Both LRM resolutions | `bash scripts/download_weights.sh lrm` | 10.0 GB |
| 2D Generator LoRA training (Qwen base only) | `bash scripts/download_weights.sh base` | 57.7 GB |
| 2D Generator inference (Qwen + both LoRAs) | `bash scripts/download_weights.sh generator` | 58.8 GB |
| Default multi-node inference (2048x1024 LRM + generator) | `bash scripts/download_weights.sh full` | 63.7 GB |

**For 2D and full inference**, also run [Control Model Preparation](#control-model-preparation) once. Third-party control models are separate from these checkpoints.

Add `--dry-run` to preview missing files, or `--verify` to check the SHA-256 of existing LFS weights. New LFS weights are verified automatically. Re-run the same command after an interruption. Matching-size files and symlinks are reused, never overwritten. For Windows or a Python-only setup, use `python scripts/download_weights.py` with the same arguments.

The downloader reads the [release manifest](https://huggingface.co/JiaJinrang/PanoWorld/blob/main/config.json). It is optional: training and inference do not call it. Manual downloads, symlinks and custom YAML paths still work.

| Component | Default Path |
| --- | --- |
| PanoWorld-LRM 1024x512 | `model_ckpt/ckpt_panoworld_lrm_1024_512.pt` |
| PanoWorld-LRM 2048x1024 | `model_ckpt/ckpt_panoworld_lrm_2048_1024.pt` |
| Qwen-Image-Edit-2509 base model | `model_ckpt/Qwen-Image-Edit-2509` |
| PanoWorld 2D Generator LoRA | `model_ckpt/pytorch_lora_weights.safetensors` |
| Qwen-Image-Lightning LoRA | `model_ckpt/Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors` |

## One-Command Scripts

### PanoWorld-LRM Inference

```bash
bash scripts/infer_lrm_1024_512.sh
bash scripts/infer_lrm_2048_1024.sh
```

Update `data.root_data_dir`, `data.data_path`, `inference.ckpt_path`, and `inference.out_dir` in the selected config before running.
After inference, the scripts automatically report the mean PSNR, SSIM, and LPIPS over all exported GT/rendered panorama pairs.

### PanoWorld-LRM Training

```bash
NUM_GPUS=8 bash scripts/train_lrm_1024_512.sh
NUM_GPUS=8 bash scripts/train_lrm_2048_1024.sh
```

The corresponding configs are `configs/train_lrm_1024_512.yaml` and `configs/train_lrm_2048_1024.yaml`. Set `data.root_data_dir` to the processed training-data root, or a list of roots, and set `data.data_path` to the matching manifest path, or list of manifest paths. Each line in a manifest is a relative scene entry such as `scene_000001/map.json`, following the same convention as `data_list/data_realsee3d/realsee3D_train.txt`. The panorama depth and depth scale are read from the current scene directory:

```text
<scene>
  map.json
  viewpoints
    <view>
      panoImage_2048.png
      depth_image.png
      depth_scale.txt
      extrinsics.txt
      transforms.json
```

### Control Model Preparation

2D Generator inference and full PanoWorld inference require geometric proxy images generated from shell-rendered panoramas. Before running either inference script, download the required public control-model code and checkpoints once:

```bash
bash panoworld_2d_generator/models/control_models/prepare_control_models.sh
```

If direct Hugging Face access is slow or unavailable, set an alternative endpoint before running the script, for example `HF_ENDPOINT=https://hf-mirror.com bash panoworld_2d_generator/models/control_models/prepare_control_models.sh`.

The script downloads PanoSAMic, MoGe, MMDetection/panopticapi, and their required public checkpoints under `panoworld_2d_generator/models/control_models/`. LRM-only training/inference and 2D Generator LoRA training do not require this step.

### PanoWorld 2D Generator

```bash
DATA_ROOT=/path/to/front3d_train_data bash scripts/train_2d_generator.sh
bash scripts/infer_2d_generator.sh
```

The default 2D training manifest is `data_list/data_front3d/train_2d_generator.jsonl`. Because the manifest stores paths relative to the processed training-data root, set `DATA_ROOT` or `TRAIN_DATA_ROOT` before launching training. The default 2D inference manifest is `data_list/data_demo_data/inference_2d_generator.jsonl`, and outputs are written to `./outputs/2d_generator_demo`. Set `MANIFEST` and `OUTPUT_DIR` to override inference. Run the control-model preparation step above before 2D inference when `geometric_proxy` inputs need to be generated from white-model panoramas. The JSONL manifest format is documented in `panoworld_2d_generator/README.md`. The checkpoint-compatible condition order is:

```text
visual_memory, geometric_proxy, style_reference
```

When a white-model panorama is used as geometry control, it is first converted
into a `geometric_proxy`; the raw `place_image.png` is not fed directly to
Qwen-Image.

### Full PanoWorld Multi-Node Inference

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All released entry points use this same environment. They first check
`PANOWORLD_PYTHON`, then `${repo}/.venv/bin/python`, and finally the current
shell `python`.

```bash
bash scripts/infer_panoworld.sh
```

Run the control-model preparation step above before launching full PanoWorld inference. `configs/inference_panoworld.yaml` enables `data.panoworld_mode=true` and directly connects LRM inference with the native 2D Generator. For each target node, the full pipeline prepares three image conditions for the 2D Generator:

You can switch between the three provided target styles by setting `data.panoworld_start_image` to `panoImage_2048_franch.png`, `panoImage_2048_simple.png`, or `panoImage_2048_chinese.png`. You can also use other image-to-image models to create additional start panoramas in new styles and use them as the first image for subsequent node generation.

- `visual_memory`: the masked LRM memory render at the target viewpoint, used as cross-node appearance and layout memory.
- `geometric_proxy`: the geometric control image converted from the shell-rendered `place_image.png`, used to constrain room structure and furniture layout.
- `style_reference`: the nearest completed panorama or the start panorama, used to transfer the target visual style.

The full-pipeline scene format follows the LRM format and additionally requires `place_image.png`, `place_depth.png`, and `place_depth_scale.txt` under each viewpoint directory.

### Panorama Viewer

```bash
bash scripts/visualize_panoworld.sh examples/full_pipeline_demo_datas/scene0000/viewpoints
```

The viewer starts a lightweight WebGL service for generated panoramas in a `viewpoints` directory. By default it binds to `0.0.0.0:8003`, enumerates the server's reachable hostnames/IP addresses, and prints browser URLs such as `http://<server-ip>:8003/`.

```bash
PORT=8003 bash scripts/visualize_panoworld.sh /path/to/viewpoints
```

If your platform provides a public hostname or proxy address, pass it explicitly so the printed URL is exact:

```bash
PUBLIC_HOST=my-server.example.com bash scripts/visualize_panoworld.sh /path/to/viewpoints
```

## Inference Cost

We report inference memory and runtime on a single NVIDIA H200 GPU, averaged over 50 runs.

| Module | Views | Resolution | Memory | Time |
| --- | ---: | --- | ---: | ---: |
| PanoWorld-LRM | 1 | 1024x512 | 6143 MiB | 0.17s |
| PanoWorld-LRM | 1 | 2048x1024 | 18823 MiB | 2.30s |
| PanoWorld-LRM | 8 | 1024x512 | 27507 MiB | 1.45s |
| PanoWorld-LRM | 8 | 2048x1024 | 108369 MiB | 20.53s |
| PanoWorld-LRM | 12 | 1024x512 | 40285 MiB | 2.28s |
| PanoWorld-LRM | 12 | 2048x1024 | OOM | OOM |
| PanoWorld-DiT | - | 1024x512 | 46742 MiB | 11.00s |

## Data

| Data | Usage | Official Data Download Link | PanoWorld Deal Data |
| --- | --- | --- | --- |
| 3D-FRONT | LRM and 2D Generator training | [Download](https://tianchi.aliyun.com/dataset/65347) | [Hugging Face Dataset](https://huggingface.co/datasets/JiaJinrang/PanoWorld/tree/main/training_data/3D-FRONT) |
| RealSee3D | LRM training/evaluation | [Download](https://github.com/realsee-developer/RealSee3D) | Coming soon (training) |
| PanoWorld evaluation assets | LRM evaluation examples | — | [Hugging Face Dataset](https://huggingface.co/datasets/JiaJinrang/PanoWorld) |

Example manifest templates are provided in `data_list/`, and sample assets are provided in `examples/`.

## Output

- **LRM inference** writes rendered target views, depth maps, and an `output_ply` directory under `inference.out_dir`.
- **Full PanoWorld inference** writes intermediate LRM memory renders and final generated panoramas back to the original viewpoint directories. Its multi-node `output_ply` directories are written under `inference.out_dir` and can be opened with SIBR Viewer or SuperSplat.

## Citation

```bibtex
@inproceedings{10.1145/3829340.3842364,
author = {Jia, Jinrang and Li, Zhenjia and Hu, Yijiang and Shi, Yifeng},
title = {PanoWorld: A Generative Spatial World Model for Consistent Whole-House Panorama Synthesis},
year = {2026},
isbn = {9798400728426},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3829340.3842364},
doi = {10.1145/3829340.3842364},
booktitle = {Proceedings of the SIGGRAPH Asia 2026 Conference Papers},
articleno = {129},
numpages = {11},
keywords = {Panorama synthesis, 3D Gaussian Splatting, Spatial world models, Virtual tours},
location = {Kuala Lumpur, Malaysia},
series = {SA Conference Papers '26}
}
```

## License

This project is released under the Apache 2.0 License. Third-party code included in this repository keeps its original license notices.

## Acknowledgements

We thank [QwenLM/Qwen-Image](https://github.com/QwenLM/Qwen-Image), [MVP](https://github.com/Gynjn/MVP), [RealSee3D](https://github.com/realsee-developer/RealSee3D), and [3D-FRONT](https://tianchi.aliyun.com/dataset/65347) for their open-source contributions.
