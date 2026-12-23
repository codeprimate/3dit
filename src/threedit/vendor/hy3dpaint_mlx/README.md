# hy3dpaint_mlx

Hunyuan3D-Paint 2.1's multiview diffusion, in its MLX port, copied from [dgrauet/Hunyuan3D-2.1-mlx](https://github.com/dgrauet/Hunyuan3D-2.1-mlx) at commit `13c70e4ea40339d0c1b366407793e436f4a2b4a9` (`hy3dpaint`). The port follows [Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) statement for statement. 3dit uses it to generate six views of a character's mesh, for `--repaint`.

- License: [LICENSE](LICENSE), the Tencent Hunyuan 3D 2.1 Community License. It does not apply in the European Union, the United Kingdom or South Korea.
- Notice: [NOTICE](NOTICE). Upstream's notice for third-party components: [UPSTREAM_NOTICE](UPSTREAM_NOTICE).
- Weights: `dgrauet/hunyuan3d-2.1-mlx`, `paint_unet.safetensors`, `paint_vae.safetensors` and `paint_dino.safetensors`, downloaded by 3dit into its model cache.
- Needs `mlx` and `mlx-arsenal` (the Metal rasterizer, by the port's author), both pinned exactly in `pyproject.toml`.

## What was copied

- `hunyuanpaintpbr_mlx/`, whole: the pipeline, the 2.5D UNet, the VAE, DINOv2, the UniPC scheduler.
- `DifferentiableRenderer/mesh_render_mlx.py`, trimmed, and `camera_utils_mlx.py`.
- `utils/multiview_utils_mlx.py`, the wrapper that drives the pipeline.

Not copied: `textureGenPipeline_mlx.py` (it writes meshes and textures beside its input), `utils/pipeline_utils_mlx.py` (view selection and baking), `utils/image_super_utils_mlx.py` (RealESRGAN; 3dit has its own upscaler), `mesh_utils_mlx.py`, `mesh_inpaint_py.py`, remeshing, UV unwrap, `cfgs/hunyuan-paint-pbr.yaml`, the torch reference, training, the shape model, the demos and the tests.

## What changed

Each changed file starts with a `Modified by 3dit` line saying what changed. Changes inside a file are marked `3dit:`.

- `hunyuanpaintpbr_mlx/pipeline_mlx.py`: `from_pretrained(unet_path, vae_path)` takes the two local weight files. Removed the Hugging Face hub download and the `HUNYUAN3D_MLX_WEIGHTS_DIR` override.
- `hunyuanpaintpbr_mlx/unet/modules_mlx.py`: `UNet2p5DConditionModelMLX.from_pretrained` takes the weights file, not its directory.
- `hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py`: attention runs in chunks of query rows when its weights would pass 4 GiB (`chunked_attention`). At 768 px the weights are one 46 GB buffer, past Metal's largest. The result is the same.
- `utils/multiview_utils_mlx.py`: `multiviewDiffusionNetMLX(unet_path, vae_path, dino_path, mode, view_size)` replaces the config object. `mode` and `view_size` are the two values the port read from its training YAML, so `omegaconf` is gone. Removed the hub lookup for the DINOv2 file. Every reference goes to the pipeline (the port passes the first alone); DINOv2 still reads the first. `on_step(done, total)` is called after each denoising step. `seed`, `steps` and `guidance` are arguments, where the port fixes seed 0, 15 steps and 3.0. Imports are package-relative.
- `DifferentiableRenderer/mesh_render_mlx.py`: kept mesh setup (`set_mesh`, from arrays, without UVs), the cameras, rasterizing, and `render_normal`, `render_position` and `render_alpha`. Removed textures, UV rasterizing, `load_mesh`, `save_mesh`, `back_project`, baking, inpainting, sketch rendering, the grid-put helpers, and the `cv2`, `mesh_utils_mlx` and `mesh_inpaint_py` imports. The constructor lost its texture and bake arguments. Every statement kept is the port's own.

The copied files hold no `print` call, so none was redirected. The wrapper turns the pipeline's progress bar off.

Left as the port has them, for whoever calls this: `forward_one` seeds Python's `random`, NumPy and MLX with 0 and sets `PL_GLOBAL_SEED` on every call. The 2 GiB MLX cache limit lived in `textureGenPipeline_mlx.py`, which is not copied; the caller sets it.

## The trimmed renderer was checked against the port

Once, by hand, on 2026-12-22 (`mlx` 0.33.0, `mlx-arsenal` 0.21.0, M1 Max). The mesh is the owner's, so the check is not a committed test.

Both renderers drew the six views (front, left, back, right, top, bottom) of one character mesh (39,849 faces) from the same vertex and face arrays: normal maps (`use_abs_coor=True`), position maps and alpha, as float arrays and as 8-bit images.

| Mesh | Size | Largest float difference | Differing 8-bit and face-id values |
|---|---|---|---|
| the experiment's input mesh | 512 px | 0.0 | 0 of 11,010,048 |
| the same after the port's remesh | 512 px | 0.0 | 0 of 11,010,048 |
| the same after the port's remesh | 2048 px | 0.0 | 0 of 176,160,768 |

The vendored renderer's 2048 px normal maps also equal the six the full port saved during the experiment, value for value (0 of 12,582,912 differ in each view).

`tests/unit/test_repaint_render.py` keeps a smaller guard: a cube's six normal, position and alpha maps (marker `gpu`; needs Metal, no weights).

## Conventions worth knowing

- `set_mesh` negates x and y, then swaps y and z, then centers the bounding box and scales the bounding sphere to a diameter of 1.15. That axis change is a mirror, so the face normals in a normal map point inward.
- The orthographic camera spans 1.2 units. NDC −1..1 maps to pixel centers 0..N−1, not to the image's edges: pixel `p` is at NDC `2p / (N − 1) − 1`.
- The port renders its condition maps at 2048 px and the wrapper downsizes them to the view size with Pillow's bicubic filter. A direct 512 px render differs from that in 18.5 % of normal-map pixels and 7.2 % of position-map pixels (edges and thin features).
