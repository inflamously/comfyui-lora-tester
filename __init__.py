from .highlight_declip import HighlightDeclip
from .lora_tester import (
    LoraDiffer, LoraFolderDiffer, LoraFolderStepper, LoraPicker, LoraPickerAdvanced,
    LoraStrengthStepper,
)
from .vae_reconstruct import (
    VAEReconstructRouter, VAEReconstructSingle, VAEReconstructImage, VAEReconstructLatent,
    VAEReconstructOptimize, VAEReconstructPredistort,
)

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

NODE_CLASS_MAPPINGS = {
    "LoraStrengthStepper": LoraStrengthStepper,
    "LoraDiffer": LoraDiffer,
    "LoraFolderDiffer": LoraFolderDiffer,
    "LoraFolderStepper": LoraFolderStepper,
    "LoraPicker": LoraPicker,
    "LoraPickerAdvanced": LoraPickerAdvanced,
    "VAEReconstructRouter": VAEReconstructRouter,
    "VAEReconstructSingle": VAEReconstructSingle,
    "VAEReconstructImage": VAEReconstructImage,
    "VAEReconstructLatent": VAEReconstructLatent,
    "VAEReconstructOptimize": VAEReconstructOptimize,
    "VAEReconstructPredistort": VAEReconstructPredistort,
    "HighlightDeclip": HighlightDeclip,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraStrengthStepper": "Lora Stepper",
    "LoraDiffer": "Lora Differ",
    "LoraFolderDiffer": "Lora Folder Differ",
    "LoraFolderStepper": "Lora Folder Stepper",
    "LoraPicker": "Lora Picker (interactive cull)",
    "LoraPickerAdvanced": "Lora Picker Advanced (SCA cull)",
    "VAEReconstructRouter": "VAE Reconstruct - Router (Dataset QA)",
    "VAEReconstructSingle": "VAE Reconstruct - Single Image (Dataset QA)",
    "VAEReconstructImage": "VAE Reconstruct - Image Scan (Dataset QA)",
    "VAEReconstructLatent": "VAE Reconstruct - Latent Scan (Dataset QA)",
    "VAEReconstructOptimize": "VAE Reconstruct - Latent Optimize (Round-Trip)",
    "VAEReconstructPredistort": "VAE Reconstruct - Predistort Correct (Round-Trip)",
    "HighlightDeclip": "Highlight De-Clip (color bleed)",
}
