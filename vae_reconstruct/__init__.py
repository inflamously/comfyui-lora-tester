"""
VAE Reconstruct (Dataset QA) - ComfyUI custom nodes.

Purpose: pre-flight check for LoRA datasets. Run images (or the cached latents
the trainer actually fed the model) through a VAE and write a side-by-side
ORIGINAL | RECONSTRUCTION | amplified DIFF | SILHOUETTE comparison, so you can
SEE which detail the VAE preserves vs. crushes BEFORE spending a training run.

Four nodes (Router is the front-end; the other three do the work):
  VAEReconstructRouter - `mode` dropdown + one `input_folder`; emits
                         (mode, folder_path, latent_path) strings. Wire `mode`
                         into all three scan nodes (gates them); wire folder_path
                         -> Image.input_folder, latent_path -> Latent.latent_folder.
  VAEReconstructSingle - encode one IMAGE already in the graph (Load Image),
                         diff the result. Quick single-image check.
  VAEReconstructImage  - encode source images in input_folder, diff the result.
  VAEReconstructLatent - decode ai-toolkit cached latents under latent_folder
                         and diff each against its exactly-cropped source image.

Routing: every scan node takes an optional `mode` input and only runs when it
matches its kind (ComfyUI executes every wired node, so non-matching ones return
a blank passthrough). Empty `mode` (no Router) => the node just runs. See
common/routing.py.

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
    modes/        - single, image, latent          (the work functions)
    nodes/        - router, single, image, latent   (the ComfyUI node classes)
"""

from .nodes.router import VAEReconstructRouter
from .nodes.single import VAEReconstructSingle
from .nodes.image import VAEReconstructImage
from .nodes.latent import VAEReconstructLatent
from .nodes.optimize import VAEReconstructOptimize
from .nodes.predistort import VAEReconstructPredistort

NODE_CLASS_MAPPINGS = {
    "VAEReconstructRouter": VAEReconstructRouter,
    "VAEReconstructSingle": VAEReconstructSingle,
    "VAEReconstructImage": VAEReconstructImage,
    "VAEReconstructLatent": VAEReconstructLatent,
    "VAEReconstructOptimize": VAEReconstructOptimize,
    "VAEReconstructPredistort": VAEReconstructPredistort,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VAEReconstructRouter": "VAE Reconstruct - Router (Dataset QA)",
    "VAEReconstructSingle": "VAE Reconstruct - Single Image (Dataset QA)",
    "VAEReconstructImage": "VAE Reconstruct - Image Scan (Dataset QA)",
    "VAEReconstructLatent": "VAE Reconstruct - Latent Scan (Dataset QA)",
    "VAEReconstructOptimize": "VAE Reconstruct - Latent Optimize (Round-Trip)",
    "VAEReconstructPredistort": "VAE Reconstruct - Predistort Correct (Round-Trip)",
}

__all__ = [
    "VAEReconstructRouter",
    "VAEReconstructSingle", "VAEReconstructImage", "VAEReconstructLatent",
    "VAEReconstructOptimize", "VAEReconstructPredistort",
    "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
]
