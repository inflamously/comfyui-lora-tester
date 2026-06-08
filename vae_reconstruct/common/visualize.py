"""Diff / silhouette computation and side-by-side strip assembly."""

import cv2
import numpy as np
import torch


def diff_to_silhouette(diff, blur_sigma=6.0, thresh=None, fill=False):
    """Convert an amplified |orig-recon| diff map to a spatial density or binary mask."""
    g = diff if diff.ndim == 2 else cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    g = 255 - g
    k = max(1, int(blur_sigma * 4))
    if k % 2 == 0:
        k += 1  # GaussianBlur needs an odd kernel size
    dens = cv2.GaussianBlur(g, (k, k), blur_sigma)
    dens = cv2.normalize(dens, None, 0, 255, cv2.NORM_MINMAX)
    if thresh is None:
        return dens.astype(np.uint8)
    _, mask = cv2.threshold(dens.astype(np.uint8), int(thresh), 255, cv2.THRESH_BINARY)
    if fill:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    return mask


def _label_panel(t, text, strip_h=24, font_scale=0.5, thickness=1):
    """Prepend a dark caption strip with white text above panel t ([H, W, 3] float 0..1)."""
    w = t.shape[1]
    bar = np.zeros((strip_h, w, 3), dtype=np.uint8)
    cv2.putText(bar, text, (6, strip_h - 7),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    bar_t = torch.from_numpy(bar.astype(np.float32) / 255.0)
    return torch.cat([bar_t, t], dim=0)  # [strip_h+H, W, 3]


def _text_banner(width, lines, line_h=22, pad=8, font_scale=0.55, thickness=1):
    """Dark banner with white multi-line text, [H, width, 3] float 0..1. For
    baking a node's measured stats onto its preview image (visible without wiring
    the status string anywhere). Long lines are clipped at the edge."""
    width = int(max(1, width))
    h = pad * 2 + line_h * max(1, len(lines))
    bar = np.zeros((h, width, 3), dtype=np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, str(t), (8, pad + line_h * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return torch.from_numpy(bar.astype(np.float32) / 255.0)


def _diff_to_sil_tensor(diff_t, blur_sigma, sil_thresh, fill):
    arr = (diff_t.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    thresh = None if sil_thresh < 0 else sil_thresh
    sil = diff_to_silhouette(arr, blur_sigma=blur_sigma, thresh=thresh, fill=fill)
    if sil.ndim == 2:
        sil = np.stack([sil, sil, sil], axis=-1)
    return torch.from_numpy(sil.astype(np.float32) / 255.0)


def _diff_to_hard_sil_tensor(diff_t, blur_sigma, fill):
    """Binary 0/1 silhouette from the strongest preserved-detail areas."""
    arr = (diff_t.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    density = diff_to_silhouette(arr, blur_sigma=blur_sigma, thresh=None, fill=False)
    if density.ndim == 3:
        density = cv2.cvtColor(density, cv2.COLOR_RGB2GRAY)

    if int(density.max()) <= int(density.min()):
        mask = np.zeros_like(density, dtype=np.uint8)
    else:
        thresh, mask = cv2.threshold(
            density.astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # Otsu can collapse to one class on very skewed maps. In that case, keep
        # only the strongest quarter so the output remains useful as a 2D mask.
        if mask.min() == mask.max():
            thresh = np.percentile(density, 75)
            mask = np.where(density >= thresh, 255, 0).astype(np.uint8)

    if fill:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    mask = np.stack([mask, mask, mask], axis=-1)
    return torch.from_numpy(mask.astype(np.float32) / 255.0)


def _build_strip(orig, recon, label_orig, label_recon,
                 diff_amplify, blur_sigma, sil_thresh, sil_fill, with_diff=True):
    h = min(orig.shape[0], recon.shape[0])
    w = min(orig.shape[1], recon.shape[1])
    orig, recon = orig[:h, :w, :], recon[:h, :w, :]

    if not with_diff:
        sil = torch.zeros_like(recon)
        hard_sil = torch.zeros_like(recon)
        strip = torch.cat([_label_panel(orig, label_orig),
                           _label_panel(recon, label_recon)], dim=1)
        return strip, sil, hard_sil

    diff = ((orig - recon).abs() * float(diff_amplify)).clamp(0, 1)
    sil = _diff_to_sil_tensor(diff, blur_sigma, sil_thresh, sil_fill)
    hard_sil = _diff_to_hard_sil_tensor(diff, blur_sigma, sil_fill)
    strip = torch.cat([
        _label_panel(orig, label_orig),
        _label_panel(recon, label_recon),
        _label_panel(diff, "DIFF - bright = loss detail | dark = kept detail"),
        _label_panel(sil, "SILHOUETTE - bright = kept detail | dark = loss detail"),
        _label_panel(hard_sil, "HARD SILHOUETTE - white = strongest kept detail"),
    ], dim=1)
    return strip, sil, hard_sil


def _pad_batch(tensors):
    max_h = max(t.shape[0] for t in tensors)
    max_w = max(t.shape[1] for t in tensors)
    padded = []
    for t in tensors:
        canvas = torch.zeros(max_h, max_w, 3, dtype=t.dtype, device=t.device)
        canvas[:t.shape[0], :t.shape[1], :] = t
        padded.append(canvas)
    return torch.stack(padded, dim=0)
