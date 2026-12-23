# Modified by 3dit (2026-12-22) from dgrauet/Hunyuan3D-2.1-mlx@13c70e4: takes the three local weight files, the mode and the view size as arguments (no config object, OmegaConf or hub lookup); passes every reference to the pipeline; on_step callback; the seed, step count and guidance scale are arguments; package-relative imports.
"""MLX multiview diffusion wrapper for the Hunyuan3D texture pipeline.

Port of ``multiview_utils.py``: the same class, methods and statements, with
the diffusers pipeline replaced by ``HunyuanPaintPipelineMLX``. Differences
are marked ``MLX:``.
"""

import os
import mlx.core as mx
import random
import numpy as np
from PIL import Image
from typing import List

from ..hunyuanpaintpbr_mlx.pipeline_mlx import HunyuanPaintPipelineMLX
from ..hunyuanpaintpbr_mlx.scheduler_mlx import UniPCMultistepSchedulerMLX


class multiviewDiffusionNetMLX:
    # 3dit: the three local weight files and the two values the reference
    # read from cfgs/hunyuan-paint-pbr.yaml (custom_pipeline, view_size)
    # replace the config object; no OmegaConf, no hub.
    def __init__(self, unet_path, vae_path, dino_path, mode="hunyuanpaintpbr", view_size=512) -> None:
        self.mode = mode

        # MLX: the pipeline class is imported, not named by custom_pipeline.
        pipeline = HunyuanPaintPipelineMLX.from_pretrained(unet_path, vae_path, dtype=mx.float16)

        pipeline.scheduler = UniPCMultistepSchedulerMLX.from_config(
            pipeline.scheduler.config, timestep_spacing="trailing"
        )
        pipeline.set_progress_bar_config(disable=True)
        pipeline.eval()
        # MLX: the views are decoded one at a time (diffusers'
        # enable_slicing). Decoding the 12 views of a 512 px run in one
        # batch, as the reference does, peaks at 24 GB of unified memory,
        # against 9 GB for the denoising loop; the images are the same.
        pipeline.vae.enable_slicing()
        setattr(pipeline, "view_size", view_size)
        # MLX: no device.
        self.pipeline = pipeline

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            from ..hunyuanpaintpbr_mlx.unet.modules_mlx import Dino_v2MLX

            # 3dit: dino_path is the converted weights file.
            self.dino_v2 = Dino_v2MLX(dino_path)
            self.dino_v2.set_dtype(mx.float16)

    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        mx.random.seed(seed)
        os.environ["PL_GLOBAL_SEED"] = str(seed)

    # 3dit: on_step(done, total) is called after each denoising step. seed,
    # steps and guidance replace the reference's fixed 0, per-scheduler count
    # (None keeps it) and 3.0.
    def __call__(
        self,
        images,
        conditions,
        prompt=None,
        custom_view_size=None,
        resize_input=False,
        on_step=None,
        seed=0,
        steps=None,
        guidance=3.0,
    ):
        pils = self.forward_one(
            images,
            conditions,
            prompt=prompt,
            custom_view_size=custom_view_size,
            resize_input=resize_input,
            on_step=on_step,
            seed=seed,
            steps=steps,
            guidance=guidance,
        )
        return pils

    def forward_one(
        self,
        input_images,
        control_images,
        prompt=None,
        custom_view_size=None,
        resize_input=False,
        on_step=None,
        seed=0,
        steps=None,
        guidance=3.0,
    ):
        self.seed_everything(seed)
        custom_view_size = custom_view_size if custom_view_size is not None else self.pipeline.view_size
        if not isinstance(input_images, List):
            input_images = [input_images]
        if not resize_input:
            input_images = [
                input_image.resize((self.pipeline.view_size, self.pipeline.view_size)) for input_image in input_images
            ]
        else:
            input_images = [input_image.resize((custom_view_size, custom_view_size)) for input_image in input_images]
        for i in range(len(control_images)):
            control_images[i] = control_images[i].resize((custom_view_size, custom_view_size))
            if control_images[i].mode == "L":
                control_images[i] = control_images[i].point(lambda x: 255 if x > 1 else 0, mode="1")
        # MLX: the generator is a PRNG key.
        kwargs = dict(generator=mx.random.key(seed))

        num_view = len(control_images) // 2
        normal_image = [[control_images[i] for i in range(num_view)]]
        position_image = [[control_images[i + num_view] for i in range(num_view)]]

        kwargs["width"] = custom_view_size
        kwargs["height"] = custom_view_size
        kwargs["num_in_batch"] = num_view
        kwargs["images_normal"] = normal_image
        kwargs["images_position"] = position_image

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            dino_hidden_states = self.dino_v2(input_images[0])
            kwargs["dino_hidden_states"] = dino_hidden_states

        sync_condition = None

        infer_steps_dict = {
            "EulerAncestralDiscreteScheduler": 30,
            "UniPCMultistepScheduler": 15,
            "DDIMScheduler": 50,
            "ShiftSNRScheduler": 15,
        }

        num_inference_steps = infer_steps_dict[self.pipeline.scheduler.__class__.__name__.removesuffix("MLX")]
        if steps is not None:  # 3dit
            num_inference_steps = steps
        if on_step is not None:

            def report_step(_pipeline, step, _timestep, _callback_kwargs):
                on_step(step + 1, num_inference_steps)
                return {}

            kwargs["callback_on_step_end"] = report_step

        # 3dit: every reference goes to the pipeline (the reference passes
        # input_images[0:1]); DINO above still reads the first alone.
        mvd_image = self.pipeline(
            input_images,
            num_inference_steps=num_inference_steps,
            prompt=prompt,
            sync_condition=sync_condition,
            guidance_scale=guidance,
            **kwargs,
        ).images

        if "pbr" in self.mode:
            mvd_image = {"albedo": mvd_image[:num_view], "mr": mvd_image[num_view:]}
            # mvd_image = {'albedo':mvd_image[:num_view]}
        else:
            mvd_image = {"hdr": mvd_image}

        return mvd_image
