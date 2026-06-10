"""Grid node that samples every lora in a folder across a list of strengths."""

from pathlib import Path

import torch

from comfy.samplers import KSampler
from comfy.sd import load_lora_for_models
from nodes import common_ksampler

from .common import decode_samples, get_lora_subfolders, label_image, load_lora_cached


class LoraFolderStepper:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "folder_path": (get_lora_subfolders(),),
                "weights": ("STRING", {"default": "0.75, 1.0, 1.25", "multiline": False, "tooltip": "Comma-separated LoRA strengths to test, for example: 0.5, 0.75, 1.0, 1.25"}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "The Classifier-Free Guidance scale balances creativity and adherence to the prompt. Higher values result in images more closely matching the prompt however too high values will negatively impact quality."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000,
                                  "tooltip": "The number of steps used in the denoising process."}),
                "latent_image": ("LATENT", {"tooltip": "The latent image to denoise."}),
                "sampler_name": (KSampler.SAMPLERS, {
                    "tooltip": "The algorithm used when sampling, this can affect the quality, speed, and style of the generated output."}),
                "scheduler": (KSampler.SCHEDULERS,
                              {"tooltip": "The scheduler controls how noise is gradually removed to form the image."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("grid_image",)
    FUNCTION = "generate_lora_grid"
    CATEGORY = "lora_tester"

    def __init__(self):
        self.lora_checkpoints = {}

    def _parse_weights(self, weights: str):
        normalized = weights.replace(";", ",").replace("\n", ",")
        parts = [part.strip() for part in normalized.split(",")]
        parts = [part for part in parts if part]

        if not parts:
            raise ValueError("No LoRA weights were provided.")

        parsed_weights = []
        invalid_parts = []

        for part in parts:
            try:
                parsed_weights.append(float(part))
            except ValueError:
                invalid_parts.append(part)

        if invalid_parts:
            raise ValueError(f"Invalid LoRA weights: {', '.join(invalid_parts)}")

        return tuple(parsed_weights)

    def generate_lora_grid(self, model, clip, vae, positive, negative, folder_path,
                           weights, cfg, steps, latent_image, sampler_name, scheduler, seed):
        lora_files = sorted(p for p in Path(folder_path).glob("*.safetensors") if p.is_file())
        if not lora_files:
            raise Exception("No LoRAs found in the specified folder.")

        weight_classes = self._parse_weights(weights)
        total_loras = len(lora_files)
        total_weights = len(weight_classes)
        final_grid = []

        for i, lora_file in enumerate(lora_files):
            print(f"\n[LoRA Tester] Processing LoRA {i + 1}/{total_loras}: {lora_file.name}")
            lora = load_lora_cached(self.lora_checkpoints, str(lora_file))  # reused across weights
            current_row = []

            for j, weight_class in enumerate(weight_classes):
                print(f"  -> Generating weight {weight_class} ({j + 1}/{total_weights})...")
                lora_patched_model, _ = load_lora_for_models(model, clip, lora, weight_class, 1.0)
                samples = common_ksampler(lora_patched_model, seed, steps,
                                          cfg, sampler_name, scheduler, positive, negative, latent_image,
                                          denoise=1)

                images = decode_samples(vae, samples[0])
                images = torch.stack([label_image(image, f"{lora_file.name}:{i}:{j}") for image in images])

                current_row.append(images.cpu())  # Take each weight image
            final_grid.append(torch.cat(current_row, dim=2))  # Concat horizontally (1,1,512,5) -> (1,1,2560)
        return (torch.cat(final_grid, dim=1),)  # Concat vertically (1,2560,n) -> (1,1,2560,n)


class LoraStrengthStepper(LoraFolderStepper):
    """
    Backward-compatible alias for the folder-based stepper node.
    This keeps the existing import/node key while exposing the
    folder_path/cfg/steps/sampler/scheduler/seed workflow plus weights.
    """

    pass
