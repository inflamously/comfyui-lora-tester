"""LoRA culling node driven by SamplerCustomAdvanced sockets.

A variant of :class:`~lora_tester.picker.LoraPicker` that samples through the
modular ``NOISE`` / ``GUIDER`` / ``SAMPLER`` / ``SIGMAS`` sockets instead of the
fixed KSampler controls (``cfg`` / ``steps`` / ``sampler_name`` / ``scheduler`` /
``seed``). This lets architecturally different diffusion models (Flux, SD3, custom
guiders) be wired in with their own sampler stacks.

Because the ``GUIDER`` already bakes in the model and conditioning, there is no
CLIP input and no per-caption columns: the grid is one image per LoRA. The LoRA
is applied per row by patching the model held inside the guider; the CLIP-side
LoRA patch is intentionally skipped (conditioning is pre-encoded in the guider).

The interactive cull UI, HTTP routes, trash logic, and pending/finished state are
all shared with :mod:`lora_tester.picker` — this node only changes how images are
sampled.
"""

import copy
from pathlib import Path

import torch

import comfy.model_management as mm
import comfy.sample
import comfy.utils
from comfy.sd import load_lora_for_models

from . import picker
from .common import decode_samples, get_lora_subfolders, label_image, load_lora_cached


def _guider_with_lora(guider, lora, strength):
    """Clone the guider with its model LoRA-patched (CLIP side skipped)."""
    patched_model, _ = load_lora_for_models(guider.model_patcher, None, lora, strength, 0)
    g = copy.copy(guider)  # shallow: conds shared (read-only), model swapped
    g.model_patcher = patched_model
    g.model_options = patched_model.model_options
    return g


def _guider_sample(guider, noise, sampler, sigmas, latent_image):
    """Replicate SamplerCustomAdvanced.sample for a single latent."""
    latent = latent_image.copy()
    samples_in = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent["samples"])
    latent["samples"] = samples_in
    noise_mask = latent.get("noise_mask")
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    out_samples = guider.sample(noise.generate_noise(latent), samples_in, sampler, sigmas,
                                denoise_mask=noise_mask, callback=None,
                                disable_pbar=disable_pbar, seed=noise.seed)
    out = latent.copy()
    out["samples"] = out_samples.to(mm.intermediate_device())
    return out


class LoraPickerAdvanced:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "folder_path": (get_lora_subfolders(),),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05,
                                       "tooltip": "LoRA strength applied to the guider's model for every sample."}),
                "min_count": ("INT", {"default": 3, "min": 1, "max": 5,
                                      "tooltip": "Stop culling once this many LoRAs remain. At or below this count the picker is skipped and nothing is trashed."}),
                "vae": ("VAE",),
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT", {"tooltip": "The latent image to denoise."}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("grid_image", "loras")
    FUNCTION = "pick"
    OUTPUT_NODE = True
    CATEGORY = "lora_tester"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # NaN != NaN -> always re-executes on re-queue

    def __init__(self):
        self.lora_checkpoints = {}

    def pick(self, folder_path, strength, min_count, vae, noise, guider, sampler, sigmas,
             latent_image, unique_id=None):
        folder = Path(folder_path)
        lora_files = sorted(p for p in folder.glob("*.safetensors") if p.is_file())
        if not lora_files:
            raise Exception("No LoRAs found in the specified folder.")

        total_loras = len(lora_files)
        row_tensors = {}  # lora name -> [1, H, W, C] labeled image
        row_images = {}   # lora name -> list of per-image {thumb, full} refs

        for i, lora_file in enumerate(lora_files):
            print(f"\n[LoraPickerAdvanced] Processing LoRA {i + 1}/{total_loras}: {lora_file.name}")
            mm.throw_exception_if_processing_interrupted()
            lora = load_lora_cached(self.lora_checkpoints, str(lora_file))
            g = _guider_with_lora(guider, lora, strength)
            out = _guider_sample(g, noise, sampler, sigmas, latent_image)

            images = decode_samples(vae, out).cpu()
            labeled = torch.stack([label_image(image, lora_file.name) for image in images])

            row_tensors[lora_file.name] = labeled
            row_images[lora_file.name] = picker._save_previews([images[0]], [labeled[0]])

        names = [p.name for p in lora_files]

        uid = str(unique_id)
        if total_loras <= min_count:
            print(f"[LoraPickerAdvanced] {total_loras} loras <= min_count ({min_count}); culling finished, nothing trashed.")
            picker._pending.pop(uid, None)
            picker._finished[uid] = names
        else:
            payload = {
                "node_id": uid,
                "min_count": min_count,
                "captions": [""],  # single column; JS hover uses captions[j] ?? ""
                "loras": [{"name": name, "images": row_images[name]} for name in names],
            }
            picker._pending[uid] = {
                "folder": str(folder),
                "files": [str(p) for p in lora_files],
                "names": names,
                "min_count": min_count,
                "payload": payload,
            }
            picker._finished.pop(uid, None)
            print(f"[LoraPickerAdvanced] Pick survivors ({total_loras} loras), then re-queue to continue the cull.")
            print(f"[LoraPickerAdvanced] Pick on the node, or open {picker._picker_url()}.")

        grid = torch.cat([row_tensors[name] for name in names], dim=1)
        return (grid, "\n".join(names))
