# lito_mlx

The networks of Apple's FLiTo (one photo to a whole object), in upstream's own MLX code where it exists, copied from [apple/ml-flito](https://github.com/apple/ml-flito) at commit `8772dd06d13565bfa4b40aa44fa67fe4cfc8a98e` (`src/lito/mlx/models`). 3dit uses it for `--as object`.

- License: [LICENSE](LICENSE) for the code, [LICENSE_MODEL](LICENSE_MODEL) for the weights (research use). Upstream's notice for third-party components: [UPSTREAM_ACKNOWLEDGEMENTS](UPSTREAM_ACKNOWLEDGEMENTS). TRELLIS, whose decoder `voxel_decoder.py` ports: [LICENSE_TRELLIS](LICENSE_TRELLIS), MIT.
- Weights: `apple/FLiTo` (`flito_1step.ckpt`), Meta's DINOv2 ViT-L/14 with registers, and the sparse-structure decoder of `microsoft/TRELLIS-image-large`, downloaded by 3dit into its model cache.
- Needs `mlx`, pinned in `pyproject.toml`.

## What was copied

- `layers.py`, unchanged.
- `dino.py`, `spatial_dino.py`: the image encoder.
- `dit_imf.py`: the one-step generator. `dit.py`: the two parts of it that `dit_imf.py` uses.
- `gaussian_decoder.py`: latent tokens and occupied voxels to Gaussians.

Not copied: the weight converters (they need the torch models; `threedit/flito.py` renames the checkpoint's keys itself), the multi-step sampler, training and the demos.

## What changed

Each changed file starts with a `Modified by 3dit` line. Imports are package-relative. `dit.py` lost `DiTBlock` and the diffusion transformer. In `gaussian_decoder.py`, cross attention takes its queries 2,048 at a time: in one call the mesh decoder needed 17 GB, in slices 4 GB, with the same result.

## What was written here

`voxel_decoder.py`. Upstream leaves two small networks in torch, and its torch code needs CUDA-only packages. This file ports both. The TRELLIS decoder was checked by hand against TRELLIS's own torch code on 2026-12-31, on one random latent: the largest difference is 0.0005 on logits from -213 to -58.

`mesh_decoder.py`. Upstream's mesh decoder is torch on spconv, also CUDA-only. This port stops at the features. `threedit/prop.py` makes the surface with marching cubes, so FlexiCubes isn't needed. Checked by hand against upstream's torch code, with its sparse convolutions rewritten for the CPU, on 2026-12-31, on a chest's 6.2 million surface distances: the median difference is 0.00006 and the largest 0.008, on values around 0.016. Upstream's 1x1 convolution reads its weight in an odd order, and the port keeps that: the weights were trained with it.

## Worth knowing

- Upstream's comments call the Gaussians' quaternions `4xyzw`. They are wxyz: upstream's renderer hands them to gsplat unchanged.
- FLiTo's world is Z up, in the cube -1..1.
