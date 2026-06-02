"""Latent-scan work function: decode ai-toolkit cached latents.

Walks `latent_folder` recursively for *.safetensors, matches each cache to its
source image (scoped to the cache's own folder), brings the cached latent into
raw decode space (FLUX.2 bn-denorm + unpatchify when needed), decodes, and
builds a SOURCE | CACHED-LATENT | DIFF | SILHOUETTE comparison strip.
"""

import os
from pathlib import Path

import torch
from comfy.utils import load_torch_file

from ..common.image_utils import RESAMPLE, _load_image, _fit_to_bucket, _to_tensor, _to_pil
from ..common.visualize import _build_strip, _pad_batch
from ..latentcache.bucket import _bucket_fit_from_meta
from ..latentcache.flux2 import _find_bn_stats, _prep_cached_latent
from ..latentcache.latent_cache import (
    _images_in_dir, _scope_dirs_for_cache, _match_by_prefix,
    _read_meta, _extract_latent,
)


def run_latent_mode(vae, latent_folder, input_folder, latent_key, scale, shift,
                    diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir):
    latpaths = sorted(p for p in Path(latent_folder).rglob("*.safetensors") if p.is_file())
    if not latpaths:
        blank = torch.zeros(1, 16, 16, 3)
        return (blank, blank, f"No .safetensors latents found in {latent_folder}")

    expected_ch = getattr(vae, "latent_channels", None)
    img_root = input_folder if (input_folder and input_folder.strip()) else None
    dir_cache = {}  # dir -> [image paths], memoized per run

    def scoped_images(lpath):
        imgs = []
        for d in _scope_dirs_for_cache(lpath, latent_folder, img_root):
            k = str(d)
            if k not in dir_cache:
                dir_cache[k] = _images_in_dir(d)
            imgs.extend(dir_cache[k])
        return imgs

    # one-time diagnostic of what is actually inside a cache file
    dkeys, dmeta = _read_meta(latpaths[0])
    print(f"[VAEReconstruct/latent] sample {latpaths[0].name} keys={dkeys} meta={dmeta}")
    print(f"[VAEReconstruct/latent] vae.latent_channels={expected_ch} | "
          f"scope dirs for sample: {[str(d) for d in _scope_dirs_for_cache(latpaths[0], latent_folder, img_root)]}")

    strips, sils, ok, no_src, miss = [], [], 0, 0, []
    for idx, lpath in enumerate(latpaths):
        try:
            sd = load_torch_file(str(lpath), safe_load=True)
            latent = _extract_latent(sd, latent_key)
            disk_dtype = latent.dtype
            latent = (latent.unsqueeze(0) if latent.dim() == 3 else latent).to(torch.float32)
            if latent.dim() != 4:
                raise ValueError(f"unexpected latent shape {tuple(latent.shape)}")

            # diagnose the RAW cached latent (the one fact that was missing):
            # shape/channel count + value range tell us raw vs bn-normalized.
            _, meta = _read_meta(lpath)
            if idx < 3:
                print(f"[VAEReconstruct/latent] {lpath.name} RAW latent "
                      f"shape={tuple(latent.shape)} dtype={disk_dtype} "
                      f"min={latent.min():.3f} max={latent.max():.3f} "
                      f"mean={latent.mean():.3f} std={latent.std():.3f}")

            # match source first; needed for exact crop + (if 128-ch) calibration.
            # scoped to THIS cache's folder so siblings' identically-named
            # images (1.png in every child dataset) can't be matched.
            src = _match_by_prefix(lpath.stem, scoped_images(lpath))
            src_img = _load_image(src) if src is not None else None
            src_fit = _bucket_fit_from_meta(src_img, meta) if src_img is not None else None

            # bring the cached latent into raw [B, C, H, W] decode space
            lc = latent.shape[1]
            bn_stats = _find_bn_stats(vae, lc) if (expected_ch and lc == expected_ch * 4) else None
            calib = None
            if expected_ch and lc == expected_ch * 4 and bn_stats is None and src_fit is not None:
                try:
                    calib = vae.encode(_to_tensor(src_fit)[:, :, :, :3])
                except Exception:
                    calib = None
            latent, note = _prep_cached_latent(latent, vae, bn_stats, calib)

            if scale != 1.0 or shift != 0.0:
                latent = latent / scale + shift
            recon = vae.decode(latent)
            if recon.dim() == 5:
                recon = recon.reshape(-1, *recon.shape[-3:])
            recon = recon[0].clamp(0, 1)
            bh, bw = int(recon.shape[0]), int(recon.shape[1])

            if src is not None:
                if src_fit is not None:
                    fit, how = src_fit, "exact crop (meta)"
                else:
                    fit, how = _fit_to_bucket(src_img, bw, bh), "center-crop approx (no meta)"
                if fit.size != (bw, bh):  # safety: align to decoded size for the diff
                    fit = fit.resize((bw, bh), RESAMPLE)
                orig = _to_tensor(fit)[0]
                strip, sil = _build_strip(
                    orig, recon, f"SOURCE {src.name} ({how})",
                    f"CACHED LATENT (decoded) {bw}x{bh}",
                    diff_amplify, blur_sigma, sil_thresh, sil_fill, with_diff=True)
            else:
                no_src += 1
                if len(miss) < 4:
                    miss.append(lpath.stem)
                strip, sil = _build_strip(
                    recon, recon, f"CACHED LATENT (decoded) {bw}x{bh}",
                    "(no source matched)",
                    diff_amplify, blur_sigma, sil_thresh, sil_fill, with_diff=False)

            _to_pil(strip).save(os.path.join(out_dir, f"{lpath.stem}_latent_compare.png"))
            strips.append(strip)
            sils.append(sil)
            ok += 1
            tag = f" <- {src.name}" if src is not None else " (no source)"
            print(f"[VAEReconstruct/latent] {lpath.name} -> {bw}x{bh}{tag}"
                  + (f" [{note}]" if note else ""))
        except Exception as e:
            print(f"[VAEReconstruct/latent] {lpath.name} FAILED: {e}")

    if not strips:
        blank = torch.zeros(1, 16, 16, 3)
        return (blank, blank, f"Decoded 0/{len(latpaths)} (all failed)")

    msg = f"Decoded {ok}/{len(latpaths)} | {ok - no_src} matched, {no_src} unmatched -> {out_dir}"
    if no_src:
        msg += f" | unmatched e.g. {miss} (no image with that filename prefix found)"
    return (_pad_batch(strips), _pad_batch(sils), msg)
