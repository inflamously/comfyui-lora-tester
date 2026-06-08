"""Predistortion correction (Spec L1 - Approach A: the biggest, reusable win).

The VAE round-trip error is mostly DETERMINISTIC: per-channel transfer is ~linear
with slope < 1 plus a highlight knee (the VAE lifts blacks, crushes whites,
flattens contrast). So instead of a per-image latent search (L3 - costly, fragile,
VRAM-hungry), MEASURE that transfer once and PREDISTORT the input to cancel it:

    recon = f(orig)            # the VAE's measured per-channel transfer
    pre   = f^-1(orig)         # feed this so the decode lands back on orig
    => decode(encode(pre)) ~ orig

No gradients, no optimization - just a measured curve, applied as a lookup.
  - 'linear' fits per-channel slope/intercept (a, b); predistort = (orig - b)/a.
  - 'curve'  fits a monotone per-channel LUT and inverts it; this also corrects
    the highlight knee the single line misses ("dampen highlights", measured).

Cheap (two encode/decode passes), legible (the fit is printed), and the same
measured transfer would apply to any image through this VAE - the reusable path
the latent optimizer never was.
"""

import numpy as np
import torch

from ..common.image_utils import _resize_long_edge, _to_tensor, _to_pil
from ..common.visualize import (
    _label_panel, _diff_to_sil_tensor, _diff_to_hard_sil_tensor, _pad_batch,
    _text_banner,
)


def _mae(a, b):
    return float((a - b).abs().mean())


def _decode_rgb(vae, z):
    return vae.decode(z)[:, :, :, :3]


def _fit_linear(o, r):
    """Least-squares per-channel transfer: r ~ a*o + b. o, r are flat 0..1."""
    om, rm = o.mean(), r.mean()
    var = ((o - om) ** 2).mean()
    if var < 1e-12:
        return 1.0, 0.0
    a = ((o - om) * (r - rm)).mean() / var
    return float(a), float(rm - a * om)


def _smooth(v, w):
    """Box moving-average (w bins) to kill per-bin noise; edges zero-padded."""
    if w <= 1:
        return v
    return np.convolve(v, np.ones(w) / w, mode="same")


def _fit_curve(o, r, k):
    """Monotone per-channel transfer LUT, anchored to the robust linear fit.

    The transfer is f(o) = a*o + b + smoothed_residual: the line carries the bulk
    (so the curve never underperforms linear), and a heavily SMOOTHED per-bin
    residual adds the highlight knee only where it is consistent. On a near-identity
    VAE the residual is just noise -> smoothing crushes it -> curve == linear.
    Empty bins contribute zero residual (graceful fall back to the line there).
    Returns (xc, fr) with f: xc -> fr."""
    a, b = _fit_linear(o, r)
    idx = np.clip((o * k).astype(np.int64), 0, k - 1)
    xc = (np.arange(k) + 0.5) / k
    cnts = np.bincount(idx, minlength=k).astype(np.float64)
    res_sum = np.bincount(idx, weights=(r - (a * o + b)), minlength=k)
    res = np.where(cnts > 0, res_sum / np.maximum(cnts, 1.0), 0.0)
    res = _smooth(res, max(1, round(k / 8)))
    fr = a * xc + b + res
    fr = np.maximum.accumulate(fr)  # isotonic (the transfer is monotone)
    return xc, fr


def _invert_channel(oc, transfer_c, fit_mode):
    """Predistort one channel: pre = f^-1(oc)."""
    if fit_mode == "linear":
        a, b = transfer_c
        return (oc - b) / a if abs(a) > 1e-6 else oc
    xc, fr = transfer_c
    # f maps xc -> fr (monotone), so f^-1 maps fr -> xc; sample it at oc.
    return np.interp(oc, fr, xc)


def _fit_transfer(o_np, r_np, fit_mode, k):
    return [(_fit_linear(o_np[..., c].reshape(-1), r_np[..., c].reshape(-1))
             if fit_mode == "linear"
             else _fit_curve(o_np[..., c].reshape(-1), r_np[..., c].reshape(-1), k))
            for c in range(3)]


def _predistort(o_np, transfer, fit_mode):
    out = np.empty_like(o_np)
    for c in range(3):
        out[..., c] = _invert_channel(o_np[..., c], transfer[c], fit_mode)
    return np.clip(out, 0.0, 1.0)


def _transfer_str(transfer, fit_mode):
    """Human-readable summary of what was measured (print what you fit)."""
    if fit_mode == "linear":
        return "  ".join(f"{ch}: a={a:.3f} b={b:+.3f}"
                         for ch, (a, b) in zip("RGB", transfer))
    # curve: report the effective slope across the mid + the highlight bin
    parts = []
    for ch, (xc, fr) in zip("RGB", transfer):
        slope = float((fr[-1] - fr[0]) / max(xc[-1] - xc[0], 1e-6))
        hi = float(fr[-1] - xc[-1])  # signed error at the top bin
        parts.append(f"{ch}: slope~{slope:.3f} hi_err={hi:+.3f}")
    return "  ".join(parts)


def _corr_strip(orig, baseline, corrected, diff_amplify, blur_sigma, sil_thresh, sil_fill):
    """ORIGINAL | BASELINE | CORRECTED | DIFF(corrected) panels + silhouette."""
    h = min(orig.shape[0], baseline.shape[0], corrected.shape[0])
    w = min(orig.shape[1], baseline.shape[1], corrected.shape[1])
    orig, baseline, corrected = orig[:h, :w, :], baseline[:h, :w, :], corrected[:h, :w, :]
    diff = ((orig - corrected).abs() * float(diff_amplify)).clamp(0, 1)
    sil = _diff_to_sil_tensor(diff, blur_sigma, sil_thresh, sil_fill)
    hard_sil = _diff_to_hard_sil_tensor(diff, blur_sigma, sil_fill)
    strip = torch.cat([
        _label_panel(orig, "ORIGINAL (target)"),
        _label_panel(baseline, "BASELINE (encode->decode)"),
        _label_panel(corrected, "CORRECTED (predistort->round-trip)"),
        _label_panel(diff, "DIFF vs CORRECTED - bright = residual loss"),
        _label_panel(hard_sil, "HARD SILHOUETTE - white = strongest kept detail"),
    ], dim=1)
    return strip, sil, hard_sil


def _frange(lo, hi, step):
    """Inclusive strength grid lo..hi by step (capped at 200 points)."""
    lo, hi = float(lo), float(hi)
    if hi < lo:
        lo, hi = hi, lo
    if not step or step <= 0:
        return [hi]
    out, v, n = [], lo, 0
    while v <= hi + 1e-9 and n < 200:
        out.append(round(v, 4))
        v += step
        n += 1
    if not out:
        return [round(hi, 4)]
    if out[-1] < hi - 1e-9:  # always test the endpoint, even on an uneven step
        out.append(round(hi, 4))
    return out


def _eval_strength(vae, o_np, pre_full_np, s, orig0):
    """Blend the full predistortion by s, round-trip it, return (mae, pre, recon)."""
    pre_np = np.clip(o_np * (1.0 - s) + pre_full_np * s, 0.0, 1.0)
    pre_t = torch.from_numpy(pre_np).unsqueeze(0).float()
    with torch.no_grad():
        recon1 = _decode_rgb(vae, vae.encode(pre_t)).clamp(0, 1)
    return _mae(recon1[0], orig0), pre_t[0], recon1[0]


def _log(msg):
    """Flushed so progress shows live in the ComfyUI console during a long sweep."""
    print(f"[vae-rt-predistort] {msg}", flush=True)


def _make_pbar(total):
    """ComfyUI UI progress bar (shows movement on the node); None if unavailable."""
    try:
        from comfy.utils import ProgressBar
        return ProgressBar(total)
    except Exception:
        return None


def run_predistort(vae, image, target_resolution, fit_mode, curve_bins, strength,
                   safe_revert, sweep, sweep_min, sweep_max, sweep_step,
                   diff_amplify, blur_sigma, sil_thresh, sil_fill):
    strips, sils, hard_sils, pre_imgs, lines = [], [], [], [], []
    s = float(strength)
    k = int(curve_bins)
    cand = _frange(sweep_min, sweep_max, sweep_step) if sweep else [s]
    n_frames = int(image.shape[0])
    pbar = _make_pbar(n_frames * len(cand))
    _log(f"start: {n_frames} frame(s) x {len(cand)} strength(s) "
         f"{'(sweep ' + str(cand) + ')' if sweep else f'[{s}]'} = "
         f"{n_frames * len(cand)} round-trip(s), fit={fit_mode}")
    for i in range(n_frames):
        pil = _resize_long_edge(_to_pil(image[i]), target_resolution)
        px = _to_tensor(pil)
        orig = px[:, :, :, :3]

        # Baseline round-trip + measure the transfer + the full (s=1) inverse ONCE.
        with torch.no_grad():
            recon0 = _decode_rgb(vae, vae.encode(orig)).clamp(0, 1)
        o_np = orig[0].cpu().numpy()
        transfer = _fit_transfer(o_np, recon0[0].cpu().numpy(), fit_mode, k)
        pre_full_np = _predistort(o_np, transfer, fit_mode)
        base_mae = _mae(recon0[0], orig[0])
        _log(f"frame {i}/{n_frames - 1}: baseline MAE {base_mae:.5f}, "
             f"{_transfer_str(transfer, fit_mode)}")

        # Evaluate each candidate strength (one round-trip each) and pick the best.
        results = []
        for j, sv in enumerate(cand):
            mae, pre0, rec1 = _eval_strength(vae, o_np, pre_full_np, sv, orig[0])
            results.append((sv, mae, pre0, rec1))
            tag = "" if not sweep else f"  [{j + 1}/{len(cand)}]"
            mark = "  <- best so far" if mae == min(r[1] for r in results) else ""
            _log(f"  frame {i} s={sv:.2f} -> MAE {mae:.5f}{tag}{mark}")
            if pbar:
                pbar.update(1)
        chosen_s, corr_mae, used_pre, corrected = min(results, key=lambda t: t[1])
        note = ""
        if corr_mae > base_mae and safe_revert:
            chosen_s, corr_mae, used_pre, corrected, note = (
                0.0, base_mae, orig[0], recon0[0], " (no gain; kept baseline)")

        strip, sil, hard_sil = _corr_strip(
            orig[0], recon0[0], corrected,
            diff_amplify, blur_sigma, sil_thresh, sil_fill)

        # Bake the measured stats (and the sweep table) onto the preview.
        drop = (1 - corr_mae / base_mae) * 100 if base_mae > 0 else 0.0
        mae_line = (f"frame {i}  MAE {base_mae:.5f} -> {corr_mae:.5f} "
                    f"({drop:+.1f}%){note}   [fit={fit_mode} strength={chosen_s:.2f}"
                    f"{' (best of sweep)' if sweep else ''}]")
        fit_line = _transfer_str(transfer, fit_mode)
        banner_lines = [mae_line, fit_line]
        if sweep:
            tbl = "  ".join(f"{sv:.2f}:{m:.5f}{'*' if sv == chosen_s else ''}"
                            for sv, m, _, _ in results)
            banner_lines.append(f"sweep {tbl}")
        banner = _text_banner(strip.shape[1], banner_lines)
        strip = torch.cat([banner, strip], dim=0)

        strips.append(strip)
        sils.append(sil)
        hard_sils.append(hard_sil)
        pre_imgs.append(used_pre)

        full = " | ".join(banner_lines)
        _log(full)
        lines.append(full)

    tag = (f"sweep {sweep_min}..{sweep_max}/{sweep_step}" if sweep
           else f"strength={s}")
    status = (f"Predistort-corrected {len(strips)} image(s) "
              f"[fit={fit_mode}, bins={k}, {tag}]\n" + "\n".join(lines))
    return (_pad_batch(strips), _pad_batch(sils), _pad_batch(hard_sils),
            _pad_batch(pre_imgs), status)
