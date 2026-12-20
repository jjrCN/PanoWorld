# PanoWorld Checkpoints

From the repository root, run `bash scripts/download_weights.sh` to download all checkpoints, or [select a smaller set](../README.md#checkpoints). You can also place the required files here manually or create symlinks with the same names:

- `ckpt_panoworld_lrm_2048_1024.pt`
- `ckpt_panoworld_lrm_1024_512.pt`
- `Qwen-Image-Edit-2509`
- `pytorch_lora_weights.safetensors`
- `Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors`

All default configs use relative paths under `model_ckpt/`.
