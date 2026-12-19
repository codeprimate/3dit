# hy3dgen_shapegen

Hunyuan3D-2's shape generation, copied from [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) at commit `f8db63096c8282cb27354314d896feba5ba6ff8a` (`hy3dgen/shapegen`). 3dit uses it to predict a character's shape from a character sheet's front, side and rear views.

- License: [LICENSE](LICENSE), the Tencent Hunyuan 3D 2.0 Community License. It does not apply in the European Union, the United Kingdom or South Korea.
- Notice: [NOTICE](NOTICE). Upstream's notice for third-party components: [UPSTREAM_NOTICE](UPSTREAM_NOTICE).
- Weights: `tencent/Hunyuan3D-2mv`, `hunyuan3d-dit-v2-mv-fast/model.fp16.safetensors`, downloaded by 3dit into its model cache.

## What was copied

`pipelines.py`, `preprocessors.py`, `schedulers.py`, `utils.py`, `models/` (conditioner, the `Hunyuan3DDiT` denoiser, the shape VAE), and the `-fast` variant's `config.yaml` as `config_mv_fast.yaml`.

Not copied: `postprocessors.py` (it writes meshes to temp files it never removes), `surface_loaders.py`, the other denoisers, texture generation and the demos.

## What changed

Each changed file starts with a `Modified by 3dit` line saying what changed.

- `pipelines.py`: `from_files()` loads local files and loads every part strictly, except the shape VAE's training-only encoder, which the checkpoint doesn't contain. It renames DINOv2 weights from transformers 4 names to transformers 5 names (`rename_dinov2_keys`). Removed `from_pretrained`, `from_single_file` and `enable_flashvdm`, which download from the hub. MPS is the default device.
- `utils.py`: the logger has no handlers; the timer is a no-op (it used CUDA events); removed `smart_load_model` (hub downloads, `~/.cache/hy3dgen`).
- `models/autoencoders/model.py`: removed the VAE's own loaders.
- `models/autoencoders/attention_blocks.py`, `models/autoencoders/model.py`, `models/denoisers/hunyuan3ddit.py`: `print` calls go to the logger, because stdout carries 3dit's output.
- `models/conditioner.py`: encoders build from their config only.
- `preprocessors.py`: Pillow instead of OpenCV.
- `models/autoencoders/attention_blocks.py`, `attention_processors.py`, `models/denoisers/hunyuan3ddit.py`: removed the CUDA-only SageAttention switch.
- `config_mv_fast.yaml`: targets point at this package.
