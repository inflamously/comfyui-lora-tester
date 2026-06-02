"""FLUX.2 latent-space repair.

FLUX.2's VAE works on raw [B, 32, h, w] latents; diffusers' pipeline does the
2x2 patchify (-> 128 ch) and per-channel BatchNorm normalization OUTSIDE the
VAE. ComfyUI's Flux2 latent format is identity, so vae.decode also wants the
raw [B, 32, h, w] form. If ai-toolkit cached the model-ready latent (128-ch,
patchified + bn-normalized), we must undo both before decoding. Reshape ops
are copied verbatim from diffusers pipeline_flux2._(un)patchify_latents.
"""

import torch


def _unpatchify_flux2(latent):
    """[B, 4C, H, W] -> [B, C, 2H, 2W] (inverse of the 2x2 patchify)."""
    b, c, h, w = latent.shape
    latent = latent.reshape(b, c // 4, 2, 2, h, w)
    latent = latent.permute(0, 1, 4, 2, 5, 3)
    return latent.reshape(b, c // 4, h * 2, w * 2)


def _patchify_flux2(latent):
    """[B, C, H, W] -> [B, 4C, H/2, W/2] (matches diffusers, for calibration)."""
    b, c, h, w = latent.shape
    latent = latent.view(b, c, h // 2, 2, w // 2, 2)
    latent = latent.permute(0, 1, 3, 5, 2, 4)
    return latent.reshape(b, c * 4, h // 2, w // 2)


def _find_bn_stats(vae, n, eps=1e-4):
    """Locate the FLUX.2 VAE's BatchNorm running stats (n-element running_mean /
    running_var) inside the wired VAE, naming-agnostically. Returns (std, mean)
    1-D tensors or None. These are the exact denorm constants the cache used."""
    try:
        sd = vae.first_stage_model.state_dict()
    except Exception:
        return None
    mean = var = None
    for k, t in sd.items():
        if not isinstance(t, torch.Tensor) or t.numel() != n:
            continue
        if k.endswith("running_mean"):
            mean = t.detach().float().reshape(-1)
        elif k.endswith("running_var"):
            var = t.detach().float().reshape(-1)
    if mean is None or var is None:
        return None
    return torch.sqrt(var + eps), mean


def _prep_cached_latent(latent, vae, bn_stats=None, calib_src_latent=None):
    """Bring an ai-toolkit cached latent into the raw [B, C, H, W] space that
    vae.decode expects. Returns (latent, note). FLUX.1 / SD store raw latents
    already (lc == vae.latent_channels) -> pass through unchanged."""
    expected = getattr(vae, "latent_channels", None)
    lc = latent.shape[1]
    if not expected or lc == expected:
        return latent, ""
    if lc == expected * 2:  # stored DiagonalGaussian params [mean, logvar]
        return latent[:, :expected], f"used mean half of {lc}-ch dist params"
    if lc == expected * 4:  # FLUX.2: patchified + bn-normalized
        if bn_stats is not None:
            std, mean = bn_stats
            latent = latent * std.view(1, -1, 1, 1).to(latent) + mean.view(1, -1, 1, 1).to(latent)
            note = "flux2: bn-denorm (vae stats) + unpatchify"
        elif calib_src_latent is not None:
            try:
                ref = _patchify_flux2(calib_src_latent.to(latent))
                cm, cs = latent.mean((0, 2, 3), keepdim=True), latent.std((0, 2, 3), keepdim=True)
                rm, rs = ref.mean((0, 2, 3), keepdim=True), ref.std((0, 2, 3), keepdim=True)
                latent = (latent - cm) / (cs + 1e-8) * rs + rm
                note = "flux2: bn-denorm (calibrated to source encode) + unpatchify"
            except Exception as e:
                note = f"flux2: calibration failed ({e}); unpatchify only, colors may be off"
        else:
            note = "flux2: WARN no bn stats and no source to calibrate; colors may be off"
        return _unpatchify_flux2(latent), note
    return latent, f"WARN {lc}-ch latent but vae expects {expected}; decoding as-is"
