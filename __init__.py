from .lora_stepper import LoraStrengthStepper
from .lora_differ import LoraDiffer
from .lora_folder_differ import LoraFolderDiffer
from .lora_check import LoraFolderStepper
from .vae_reconstruct import (
    VAEReconstructRouter, VAEReconstructSingle, VAEReconstructImage, VAEReconstructLatent,
    VAEReconstructOptimize, VAEReconstructPredistort,
)
from .highlight_declip import HighlightDeclip

NODE_CLASS_MAPPINGS = {
    "LoraStrengthStepper": LoraStrengthStepper,
    "LoraDiffer": LoraDiffer,
    "LoraFolderDiffer": LoraFolderDiffer,
    "LoraFolderStepper": LoraFolderStepper,
    "VAEReconstructRouter": VAEReconstructRouter,
    "VAEReconstructSingle": VAEReconstructSingle,
    "VAEReconstructImage": VAEReconstructImage,
    "VAEReconstructLatent": VAEReconstructLatent,
    "VAEReconstructOptimize": VAEReconstructOptimize,
    "VAEReconstructPredistort": VAEReconstructPredistort,
    "HighlightDeclip": HighlightDeclip
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraStrengthStepper": "Lora Stepper",
    "LoraDiffer": "Lora Differ",
    "LoraFolderDiffer": "Lora Folder Differ",
    "LoraFolderStepper": "Lora Folder Stepper",
    "VAEReconstructRouter": "VAE Reconstruct - Router (Dataset QA)",
    "VAEReconstructSingle": "VAE Reconstruct - Single Image (Dataset QA)",
    "VAEReconstructImage": "VAE Reconstruct - Image Scan (Dataset QA)",
    "VAEReconstructLatent": "VAE Reconstruct - Latent Scan (Dataset QA)",
    "VAEReconstructOptimize": "VAE Reconstruct - Latent Optimize (Round-Trip)",
    "VAEReconstructPredistort": "VAE Reconstruct - Predistort Correct (Round-Trip)",
    "HighlightDeclip": "Highlight De-Clip (color bleed)"
}
