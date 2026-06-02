"""Constants and small image / tensor helpers shared across the package."""

import numpy as np
import torch
from PIL import Image, ImageOps

# Pillow renamed the resampling enum; support old and new.
try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE = Image.LANCZOS

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# Input dimensions are rounded down to a multiple of this before the VAE.
# 16 is safe for the FLUX-family VAEs. If FLUX.2 ever needs 32, change this one line.
ROUND_TO = 16


def _round_down(x, m=ROUND_TO):
    return max(m, (int(x) // m) * m)


def _load_image(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # respect camera rotation
    return img.convert("RGB")


def _resize_long_edge(img, target_long):
    """Resize so the longest edge == target_long (preserve aspect), then round
    both dims to a multiple of ROUND_TO. target_long <= 0 means keep native size."""
    w, h = img.size
    if target_long and target_long > 0:
        if w >= h:
            nw, nh = target_long, round(h * target_long / w)
        else:
            nw, nh = round(w * target_long / h), target_long
    else:
        nw, nh = w, h
    return img.resize((_round_down(nw), _round_down(nh)), RESAMPLE)


def _fit_to_bucket(img, bw, bh):
    """Cover-resize then center-crop a PIL image to exactly (bw, bh).

    Approximates ai-toolkit's "shrink then central crop" bucket transform.
    Assumes default center-crop bucketing - NO point-of-interest crop and NO
    flip augmentation. If the dataset uses those, this fit (and thus the diff)
    will be slightly misaligned. The exact crop lives in the cache's
    get_latent_info_dict (scale_to_*/crop_*); wire it in here for pixel-perfect."""
    w, h = img.size
    scale = max(bw / w, bh / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((nw, nh), RESAMPLE)
    left, top = (nw - bw) // 2, (nh - bh) // 2
    return img.crop((left, top, left + bw, top + bh))


def _to_tensor(img):
    a = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(a).unsqueeze(0)  # [1, H, W, C]


def _to_pil(t):  # t: [H, W, C] float 0..1
    a = (t.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(a)
