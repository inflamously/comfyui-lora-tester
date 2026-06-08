"""Node: VAE Reconstruct - Latent Scan.

Decodes ai-toolkit cached latents found under `latent_folder` and compares each
against its (exactly-cropped) source image. See ../modes/latent.py.

Design: this node does NOT load a VAE. Wire ComfyUI's "Load VAE" node into the
`vae` input. ComfyUI handles scaling/latent-format/device/tiling correctly.
"""

import os

import folder_paths

from ..modes.latent import run_latent_mode
from ..common.routing import MODE_LATENT, is_skipped, blank_result


class VAEReconstructLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "latent_folder": ("STRING", {"default": "",
                    "tooltip": "DATASET folder, or a ROOT of many child datasets, each holding its images and a _latent_cache subfolder. Searched recursively for caches; each cache is matched to a source image in ITS OWN folder."}),
                "diff_amplify": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 50.0, "step": 0.5}),
                "blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 50.0, "step": 0.5}),
                "sil_thresh": ("INT", {"default": -1, "min": -1, "max": 255, "step": 1}),
                "sil_fill": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mode": ("STRING", {"default": "", "forceInput": True,
                    "tooltip": "Optional: wire from the Router. This node runs only when mode == 'latent cache'."}),
                "input_folder": ("STRING", {"default": "",
                    "tooltip": "Optional separate image root mirroring the latent tree. Used to find source images when they don't sit beside the cache."}),
                "latent_key": ("STRING", {"default": "",
                    "tooltip": "Tensor key inside the safetensors. Empty = auto-detect."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.0001, "max": 100.0, "step": 0.0001,
                    "tooltip": "Calibration only: latent = latent/scale + shift before decode. Leave at 1.0 unless decoded colors look wrong vs the encode-mode reconstruct."}),
                "shift": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.0001,
                    "tooltip": "See scale."}),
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

    def run(self, vae, latent_folder, diff_amplify, blur_sigma, sil_thresh, sil_fill,
            mode="", input_folder="", latent_key="", scale=1.0, shift=0.0):
        if is_skipped(mode, MODE_LATENT):
            return blank_result(f"skipped (mode={mode})", image_outputs=3)
        out_dir = folder_paths.get_temp_directory()
        os.makedirs(out_dir, exist_ok=True)
        if not (latent_folder and latent_folder.strip()):
            raise ValueError("latent_folder is required")
        if not os.path.isdir(latent_folder):
            raise ValueError(f"latent_folder does not exist: {latent_folder}")
        return run_latent_mode(vae, latent_folder, input_folder, latent_key, scale, shift,
                               diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir)
