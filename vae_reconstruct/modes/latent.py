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
from ..common.routing import blank_result
from ..latentcache.bucket import _bucket_fit_from_meta
from ..latentcache.flux2 import _find_bn_stats, _prep_cached_latent
from ..latentcache.latent_cache import (
    _images_in_dir, _scope_dirs_for_cache, _match_by_prefix,
    _read_meta, _extract_latent,
)


def _make_scoped_images(latent_folder, img_root):
    """Return a `scoped_images(lpath)` lookup that memoizes dir scans per run."""
    dir_cache = {}  # dir -> [image paths]

    def scoped_images(lpath):
        imgs = []
        for d in _scope_dirs_for_cache(lpath, latent_folder, img_root):
            k = str(d)
            if k not in dir_cache:
                dir_cache[k] = _images_in_dir(d)
            imgs.extend(dir_cache[k])
        return imgs

    return scoped_images


def _print_run_header(latpaths, expected_ch, latent_folder, img_root):
    """One-time diagnostic of what is actually inside a cache file."""
    dkeys, dmeta = _read_meta(latpaths[0])
    print(f"[VAEReconstruct/latent] sample {latpaths[0].name} keys={dkeys} meta={dmeta}")
    scope = [str(d) for d in _scope_dirs_for_cache(latpaths[0], latent_folder, img_root)]
    print(f"[VAEReconstruct/latent] vae.latent_channels={expected_ch} | "
          f"scope dirs for sample: {scope}")


def _load_latent(lpath, latent_key):
    """Load cache file -> [B, C, H, W] float32 latent + its on-disk dtype."""
    sd = load_torch_file(str(lpath), safe_load=True)
    latent = _extract_latent(sd, latent_key)
    disk_dtype = latent.dtype
    latent = (latent.unsqueeze(0) if latent.dim() == 3 else latent).to(torch.float32)
    if latent.dim() != 4:
        raise ValueError(f"unexpected latent shape {tuple(latent.shape)}")
    return latent, disk_dtype


def _diagnose_raw_latent(lpath, latent, disk_dtype):
    """Print shape/range of the RAW cached latent (raw vs bn-normalized tell)."""
    print(f"[VAEReconstruct/latent] {lpath.name} RAW latent "
          f"shape={tuple(latent.shape)} dtype={disk_dtype} "
          f"min={latent.min():.3f} max={latent.max():.3f} "
          f"mean={latent.mean():.3f} std={latent.std():.3f}")


def _match_source(lpath, scoped_images, meta):
    """Match cache stem to a scoped source image; return (src, src_img, src_fit).

    Scoped to THIS cache's folder so siblings' identically-named images
    (1.png in every child dataset) can't be matched.
    """
    src = _match_by_prefix(lpath.stem, scoped_images(lpath))
    src_img = _load_image(src) if src is not None else None
    src_fit = _bucket_fit_from_meta(src_img, meta) if src_img is not None else None
    return src, src_img, src_fit


def _to_decode_space(latent, vae, expected_ch, src_fit):
    """Bring cached latent into raw [B, C, H, W] decode space.

    FLUX.2 packs 4x; when channel count is 4*expected use bn-denorm stats, or
    calibrate from the source encode if stats are missing.
    """
    lc = latent.shape[1]
    is_packed = bool(expected_ch and lc == expected_ch * 4)
    bn_stats = _find_bn_stats(vae, lc) if is_packed else None
    calib = None
    if is_packed and bn_stats is None and src_fit is not None:
        try:
            calib = vae.encode(_to_tensor(src_fit)[:, :, :, :3])
        except Exception:
            calib = None
    return _prep_cached_latent(latent, vae, bn_stats, calib)


def _decode(latent, vae, scale, shift):
    """Apply scale/shift, decode, normalize to [H, W, C] in [0, 1]; return recon, w, h."""
    if scale != 1.0 or shift != 0.0:
        latent = latent / scale + shift
    recon = vae.decode(latent)
    if recon.dim() == 5:
        recon = recon.reshape(-1, *recon.shape[-3:])
    recon = recon[0].clamp(0, 1)
    bh, bw = int(recon.shape[0]), int(recon.shape[1])
    return recon, bw, bh


def _build_compare(recon, bw, bh, src, src_img, src_fit,
                   diff_amplify, blur_sigma, sil_thresh, sil_fill):
    """Build SOURCE|CACHED|DIFF|SIL strip, or CACHED-only when no source matched."""
    if src is None:
        strip, sil, hard_sil = _build_strip(
            recon, recon, f"CACHED LATENT (decoded) {bw}x{bh}",
            "(no source matched)",
            diff_amplify, blur_sigma, sil_thresh, sil_fill, with_diff=False)
        return strip, sil, hard_sil

    if src_fit is not None:
        fit, how = src_fit, "exact crop (meta)"
    else:
        fit, how = _fit_to_bucket(src_img, bw, bh), "center-crop approx (no meta)"
    if fit.size != (bw, bh):  # safety: align to decoded size for the diff
        fit = fit.resize((bw, bh), RESAMPLE)
    orig = _to_tensor(fit)[0]
    strip, sil, hard_sil = _build_strip(
        orig, recon, f"SOURCE {src.name} ({how})",
        f"CACHED LATENT (decoded) {bw}x{bh}",
        diff_amplify, blur_sigma, sil_thresh, sil_fill, with_diff=True)
    return strip, sil, hard_sil


def _process_cache(lpath, idx, vae, expected_ch, scoped_images, latent_key,
                   scale, shift, diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir):
    """Decode one cache file -> (strip, sil, hard_sil, src). Raises on failure."""
    latent, disk_dtype = _load_latent(lpath, latent_key)
    _, meta = _read_meta(lpath)
    if idx < 3:
        _diagnose_raw_latent(lpath, latent, disk_dtype)

    # match source first; needed for exact crop + (if packed) calibration.
    src, src_img, src_fit = _match_source(lpath, scoped_images, meta)

    latent, note = _to_decode_space(latent, vae, expected_ch, src_fit)
    recon, bw, bh = _decode(latent, vae, scale, shift)

    strip, sil, hard_sil = _build_compare(
        recon, bw, bh, src, src_img, src_fit,
        diff_amplify, blur_sigma, sil_thresh, sil_fill)
    _to_pil(strip).save(os.path.join(out_dir, f"{lpath.stem}_latent_compare.png"))

    tag = f" <- {src.name}" if src is not None else " (no source)"
    print(f"[VAEReconstruct/latent] {lpath.name} -> {bw}x{bh}{tag}"
          + (f" [{note}]" if note else ""))
    return strip, sil, hard_sil, src


def run_latent_mode(vae, latent_folder, input_folder, latent_key, scale, shift,
                    diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir):
    latpaths = sorted(p for p in Path(latent_folder).rglob("*.safetensors") if p.is_file())
    if not latpaths:
        return blank_result(
            f"No .safetensors latents found in {latent_folder}", image_outputs=3)

    expected_ch = getattr(vae, "latent_channels", None)
    img_root = input_folder if (input_folder and input_folder.strip()) else None
    scoped_images = _make_scoped_images(latent_folder, img_root)

    _print_run_header(latpaths, expected_ch, latent_folder, img_root)

    strips, sils, hard_sils, ok, no_src, miss = [], [], [], 0, 0, []
    for idx, lpath in enumerate(latpaths):
        try:
            strip, sil, hard_sil, src = _process_cache(
                lpath, idx, vae, expected_ch, scoped_images, latent_key,
                scale, shift, diff_amplify, blur_sigma, sil_thresh, sil_fill, out_dir)
            strips.append(strip)
            sils.append(sil)
            hard_sils.append(hard_sil)
            ok += 1
            if src is None:
                no_src += 1
                if len(miss) < 4:
                    miss.append(lpath.stem)
        except Exception as e:
            print(f"[VAEReconstruct/latent] {lpath.name} FAILED: {e}")

    if not strips:
        return blank_result(f"Decoded 0/{len(latpaths)} (all failed)", image_outputs=3)

    msg = f"Decoded {ok}/{len(latpaths)} | {ok - no_src} matched, {no_src} unmatched -> {out_dir}"
    if no_src:
        msg += f" | unmatched e.g. {miss} (no image with that filename prefix found)"
    return (_pad_batch(strips), _pad_batch(sils), _pad_batch(hard_sils), msg)
