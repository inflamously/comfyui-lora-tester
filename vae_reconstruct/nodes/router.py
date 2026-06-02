"""Node: VAE Reconstruct - Router (front-end config emitter).

Pick a `mode` and give one `input_folder` (the folder where either the images
or ai-toolkit's _latent_cache lives). The Router emits:

    mode         -> wire into EVERY scan node's `mode` input (gates them)
    folder_path  -> wire into VAEReconstructImage.input_folder   (non-empty only in 'image folder' mode)
    latent_path  -> wire into VAEReconstructLatent.latent_folder (non-empty only in 'latent cache' mode)

The single-image node has no path; wire only `mode` into it and feed its IMAGE
from a Load Image node. Each scan node runs only when `mode` matches its kind,
otherwise it returns a blank passthrough (ComfyUI executes every wired node).

This node does no reconstruction itself - it just routes the choice.
"""

from ..common.routing import MODES, MODE_FOLDER, MODE_LATENT, MODE_SINGLE


class VAEReconstructRouter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (MODES, {"default": MODE_SINGLE,
                    "tooltip": "Which source to reconstruct. Drives the gating of the downstream scan nodes."}),
                "input_folder": ("STRING", {"default": "",
                    "tooltip": "Folder where the images (image-folder mode) or ai-toolkit _latent_cache (latent mode) live. Ignored in single-image mode."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("mode", "folder_path", "latent_path")
    FUNCTION = "run"
    CATEGORY = "dataset/qa"

    def run(self, mode, input_folder):
        path = input_folder or ""
        folder_path = path if mode == MODE_FOLDER else ""
        latent_path = path if mode == MODE_LATENT else ""
        return (mode, folder_path, latent_path)
