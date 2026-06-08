"""Node: VAE Reconstruct - Image Scan.

Encodes every image in a folder through the VAE (encode -> decode) and writes
ORIGINAL | RECONSTRUCTION | DIFF | SILHOUETTE strips. See ../modes/image.py.

Design: this node does NOT load a VAE. Wire ComfyUI's "Load VAE" node into the
`vae` input. ComfyUI handles scaling/latent-format/device/tiling correctly.
"""

import os

import folder_paths

from ..modes.image import run_image_mode
from ..common.routing import MODE_FOLDER, is_skipped, blank_result


class VAEReconstructImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "input_folder": ("STRING", {"default": ""}),
                "target_resolution": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 16}),
                "diff_amplify": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 50.0, "step": 0.5}),
                "blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 50.0, "step": 0.5}),
                "sil_thresh": ("INT", {"default": -1, "min": -1, "max": 255, "step": 1}),
                "sil_fill": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mode": ("STRING", {"default": "", "forceInput": True,
                    "tooltip": "Optional: wire from the Router. This node runs only when mode == 'image folder'."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("previews", "silhouettes", "hard_silhouettes", "status")
    FUNCTION = "run"
    CATEGORY = "dataset/qa"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, vae, input_folder, target_resolution, diff_amplify,
            blur_sigma, sil_thresh, sil_fill, mode=""):
        if is_skipped(mode, MODE_FOLDER):
            return blank_result(f"skipped (mode={mode})", image_outputs=3)
        out_dir = folder_paths.get_temp_directory()
        os.makedirs(out_dir, exist_ok=True)
        if not os.path.isdir(input_folder):
            raise ValueError(f"input_folder does not exist: {input_folder}")
        return run_image_mode(vae, input_folder, target_resolution,
                              diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir)
