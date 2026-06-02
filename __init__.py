from .lora_stepper import LoraStrengthStepper
from .lora_differ import LoraDiffer
from .lora_folder_differ import LoraFolderDiffer
from .lora_check import LoraFolderStepper
from .vae_reconstruct import VAEReconstructImage, VAEReconstructLatent

NODE_CLASS_MAPPINGS = {
    "LoraStrengthStepper": LoraStrengthStepper,
    "LoraDiffer": LoraDiffer,
    "LoraFolderDiffer": LoraFolderDiffer,
    "LoraFolderStepper": LoraFolderStepper,
    "VAEReconstructImage": VAEReconstructImage,
    "VAEReconstructLatent": VAEReconstructLatent
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraStrengthStepper": "Lora Stepper",
    "LoraDiffer": "Lora Differ",
    "LoraFolderDiffer": "Lora Folder Differ",
    "LoraFolderStepper": "Lora Folder Stepper",
    "VAEReconstructImage": "VAE Reconstruct - Image Scan (Dataset QA)",
    "VAEReconstructLatent": "VAE Reconstruct - Latent Scan (Dataset QA)"
}
