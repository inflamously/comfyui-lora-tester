"""Image-scan work function: encode source images (original behavior).

Walks `input_folder` recursively, runs each image through vae.encode -> decode,
and builds an ORIGINAL | RECONSTRUCTION | DIFF | SILHOUETTE comparison strip.
"""

import os
from pathlib import Path

import torch

from ..common.image_utils import (
    IMAGE_EXTS, _load_image, _resize_long_edge, _to_tensor, _to_pil,
)
from ..common.visualize import _build_strip, _pad_batch


def run_image_mode(vae, input_folder, target_resolution,
                   diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir):
    imagepaths = []
    for root, dirs, files in os.walk(input_folder):
        for f in files:
            if str(f).lower().endswith(IMAGE_EXTS):
                imagepaths.append(Path(root) / f)
    if not imagepaths:
        blank = torch.zeros(1, 16, 16, 3)
        return (blank, blank, f"No images found in {input_folder}")

    strips, sils, ok = [], [], 0
    for fpath in imagepaths:
        try:
            img = _resize_long_edge(_load_image(fpath), target_resolution)
            px = _to_tensor(img)
            latent = vae.encode(px[:, :, :, :3])
            recon = vae.decode(latent)[0].clamp(0, 1)
            orig = px[0]
            strip, sil = _build_strip(orig, recon, "ORIGINAL",
                                      "RECONSTRUCTION (VAE result)",
                                      diff_amplify, blur_sigma, sil_thresh, sil_fill)
            stem = os.path.basename(fpath).split(".")[0]
            _to_pil(strip).save(os.path.join(out_dir, f"{stem}_compare.png"))
            strips.append(strip)
            sils.append(sil)
            ok += 1
            print(f"[VAEReconstruct] {fpath} OK")
        except Exception as e:
            print(f"[VAEReconstruct] {fpath} FAILED: {e}")

    if not strips:
        blank = torch.zeros(1, 16, 16, 3)
        return (blank, blank, f"Processed 0/{len(imagepaths)} (all failed)")
    return (_pad_batch(strips), _pad_batch(sils),
            f"Processed {ok}/{len(imagepaths)} -> {out_dir}")
