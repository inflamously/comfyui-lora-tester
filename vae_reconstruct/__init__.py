"""
VAE Reconstruct (Dataset QA) - ComfyUI custom nodes.

Purpose: pre-flight check for LoRA datasets. Run images (or the cached latents
the trainer actually fed the model) through a VAE and write a side-by-side
ORIGINAL | RECONSTRUCTION | amplified DIFF | SILHOUETTE comparison, so you can
SEE which detail the VAE preserves vs. crushes BEFORE spending a training run.

Two nodes:
  VAEReconstructImage  - encode source images in input_folder, diff the result.
  VAEReconstructLatent - decode ai-toolkit cached latents under latent_folder
                         and diff each against its exactly-cropped source image.

Latent-scan details: ai-toolkit names each cache file
`{image_basename_no_ext}_{md5hash}.safetensors`, so the source image is matched
by longest `stem + "_"` prefix, SCOPED to the cache's own folder (so identically
named 1.png/2.png in sibling child datasets can't cross-match). The source panel
reproduces ai-toolkit's exact flip -> resize(BICUBIC) -> crop from the cache's
safetensors metadata; falls back to a center-crop approximation if keys missing.
FLUX.2: when cached channels == vae.latent_channels*4 the latent is patchified +
bn-normalized; the node bn-denormalizes (VAE running stats, else calibrated to
the encoded source) and unpatchifies back to raw before decoding.

Design: these nodes do NOT load a VAE. Wire ComfyUI's "Load VAE" node into the
`vae` input. ComfyUI handles scaling/latent-format/device/tiling correctly.

Package layout:
    common/       - image_utils, visualize        (generic IO + diff drawing)
    latentcache/  - bucket, flux2, latent_cache    (ai-toolkit cache domain)
    image_scan/   - mode, node                      (VAEReconstructImage)
    latent_scan/  - mode, node                      (VAEReconstructLatent)
"""

from .image_scan.node import VAEReconstructImage
from .latent_scan.node import VAEReconstructLatent

NODE_CLASS_MAPPINGS = {
    "VAEReconstructImage": VAEReconstructImage,
    "VAEReconstructLatent": VAEReconstructLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VAEReconstructImage": "VAE Reconstruct - Image Scan (Dataset QA)",
    "VAEReconstructLatent": "VAE Reconstruct - Latent Scan (Dataset QA)",
}

__all__ = [
    "VAEReconstructImage", "VAEReconstructLatent",
    "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
]
