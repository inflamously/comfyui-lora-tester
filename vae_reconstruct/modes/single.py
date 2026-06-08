"""Single-image-scan work function: encode one (or a small batch of) IMAGE
tensor(s) already loaded in the graph, instead of walking a folder.

Input `image` is ComfyUI's IMAGE tensor [B, H, W, C] float 0..1 (e.g. from a
Load Image node). Each frame is resized like the folder mode (long edge ->
target_resolution, dims rounded to a VAE-safe multiple) then encode -> decode,
and an ORIGINAL | RECONSTRUCTION | DIFF | SILHOUETTE strip is built.
"""

from ..common.image_utils import _resize_long_edge, _to_tensor, _to_pil
from ..common.visualize import _build_strip, _pad_batch


def run_single_image(vae, image, target_resolution,
                     diff_amplify, blur_sigma, sil_thresh, sil_fill):
    strips, sils, hard_sils = [], [], []
    for i in range(int(image.shape[0])):
        pil = _resize_long_edge(_to_pil(image[i]), target_resolution)
        px = _to_tensor(pil)
        latent = vae.encode(px[:, :, :, :3])
        recon = vae.decode(latent)[0].clamp(0, 1)
        strip, sil, hard_sil = _build_strip(
            px[0], recon, "ORIGINAL", "RECONSTRUCTION (VAE result)",
            diff_amplify, blur_sigma, sil_thresh, sil_fill)
        strips.append(strip)
        sils.append(sil)
        hard_sils.append(hard_sil)
    status = f"Reconstructed {len(strips)} image(s)"
    return (_pad_batch(strips), _pad_batch(sils), _pad_batch(hard_sils), status)
