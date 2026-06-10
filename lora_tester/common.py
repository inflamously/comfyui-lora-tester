"""Shared helpers for the lora_tester nodes."""

import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

import folder_paths
from comfy.utils import load_torch_file


def get_lora_subfolders():
    """All subfolders under the models lora root, skipping picker trash folders."""
    lora_root = list(filter(lambda x: "models" in x, folder_paths.get_folder_paths("loras")))[0]

    subdirs = []
    for root, dirs, _ in os.walk(lora_root):
        for dir in dirs:
            if dir == "trash":  # skip Lora Picker trash folders
                continue
            subdirs.append(os.path.join(root, dir))

    return subdirs


def load_lora_cached(cache: dict, lora_file: str):
    """Load a lora state dict, memoized in the caller-owned cache dict."""
    if lora_file not in cache:
        cache[lora_file] = load_torch_file(lora_file, safe_load=True)
    return cache[lora_file]


class SingleSlotLoraLoader:
    """Caches only the most recently loaded lora, keyed by resolved path."""

    def __init__(self):
        self.loaded_lora = None

    def load_lora(self, lora_name):
        if lora_name == "None":
            return None

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        if self.loaded_lora and self.loaded_lora[0] == lora_path:
            return self.loaded_lora[1]

        lora = load_torch_file(lora_path, safe_load=True)
        self.loaded_lora = (lora_path, lora)
        return lora


def decode_samples(vae, samples: dict[str, Tensor]) -> Tensor:
    latent = samples["samples"]
    if latent.is_nested:
        latent = latent.unbind()[0]

    images = vae.decode(latent)
    if len(images.shape) == 5:  # Combine batches
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def label_image(img_tensor: Tensor, label: str, font_size: int = 18) -> Tensor:
    """img_tensor: HWC float32 [0,1]; draws a label bar along the bottom edge."""
    img = Image.fromarray((img_tensor.numpy() * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    bar_height = font_size + 8
    draw.rectangle([0, img.height - bar_height, img.width, img.height], fill=(0, 0, 0, 180))
    draw.text((4, img.height - bar_height + 4), label, fill=(255, 255, 220), font_size=font_size)

    return torch.from_numpy(np.array(img)).float() / 255.0


def downscale(img_hwc: Tensor, max_size: int) -> Tensor:
    pil = Image.fromarray((img_hwc.numpy() * 255).astype(np.uint8))
    pil.thumbnail((max_size, max_size), Image.LANCZOS)
    return torch.from_numpy(np.array(pil)).float() / 255.0
