"""Node: VAE Reconstruct - Single Image.

Takes one IMAGE already in the graph (wire a Load Image node in), runs it
through the VAE, and outputs the ORIGINAL | RECONSTRUCTION | DIFF | SILHOUETTE
strip. Wire `previews` into a Preview Image node for a quick single-image check.

Design: this node does NOT load a VAE. Wire ComfyUI's "Load VAE" node into the
`vae` input. ComfyUI handles scaling/latent-format/device/tiling correctly.
"""

from ..modes.single import run_single_image
from ..common.routing import MODE_SINGLE, is_skipped, blank_result


class VAEReconstructSingle:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "target_resolution": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 16,
                    "tooltip": "Long edge is resized to this (dims rounded to a VAE-safe multiple). 0 = keep native size."}),
                "diff_amplify": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 50.0, "step": 0.5}),
                "blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 50.0, "step": 0.5}),
                "sil_thresh": ("INT", {"default": -1, "min": -1, "max": 255, "step": 1}),
                "sil_fill": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mode": ("STRING", {"default": "", "forceInput": True,
                    "tooltip": "Optional: wire from the Router. This node runs only when mode == 'single image'."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("previews", "silhouettes", "hard_silhouettes", "status")
    FUNCTION = "run"
    CATEGORY = "dataset/qa"

    def run(self, vae, image, target_resolution, diff_amplify,
            blur_sigma, sil_thresh, sil_fill, mode=""):
        if is_skipped(mode, MODE_SINGLE):
            return blank_result(f"skipped (mode={mode})", image_outputs=3)
        return run_single_image(vae, image, target_resolution,
                                diff_amplify, blur_sigma, sil_thresh, sil_fill)
