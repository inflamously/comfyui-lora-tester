"""Exact bucket transform reproduced from ai-toolkit cache metadata.

ai-toolkit writes the EXACT transform it applied into each cache file's
safetensors metadata (get_meta_for_safetensors(get_latent_info_dict())). The
order it used (dataloader_mixins.load_and_process_image) is:
    flip -> resize((scale_to_width, scale_to_height), BICUBIC) -> crop box
Reproducing that gives a pixel-exact source for the diff instead of guessing
with a center crop. crop_width/crop_height equal the final bucket pixel dims.
"""

from PIL import Image


def _meta_int(meta, key):
    v = meta.get(key)
    if v is None or v == "":
        return None
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _meta_flag(meta, key):
    v = meta.get(key)
    return v is not None and str(v).strip().lower() in ("1", "true", "yes", "on")


def _bucket_fit_from_meta(img, meta):
    """Pixel-exact reproduction of ai-toolkit's bucket transform from cache
    metadata. Returns the cropped PIL image, or None if crop fields are absent
    (then the caller falls back to the center-crop approximation)."""
    sw, sh = _meta_int(meta, "scale_to_width"), _meta_int(meta, "scale_to_height")
    cx, cy = _meta_int(meta, "crop_x"), _meta_int(meta, "crop_y")
    cw, ch = _meta_int(meta, "crop_width"), _meta_int(meta, "crop_height")
    if None in (sw, sh, cx, cy, cw, ch):
        return None
    if _meta_flag(meta, "flip_x"):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if _meta_flag(meta, "flip_y"):
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img = img.resize((sw, sh), Image.BICUBIC)  # ai-toolkit uses BICUBIC, not LANCZOS
    return img.crop((cx, cy, cx + cw, cy + ch))
