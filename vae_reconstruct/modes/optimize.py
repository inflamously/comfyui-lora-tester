"""Latent-optimization work function (Spec L3 - Approach C, the fidelity ceiling).

Treat the VAE as a fixed lossy channel and, per image, search for the latent
`z` whose decode best matches the original pixels:

    z0 = encode(x)                      # the VAE's own guess
    z  = argmin_z  || decode(z) - x ||  # Adam, ~30 steps, starting from z0

This is NOT a reusable curve (that is L1/L2); it is a per-image refit that buys
the most fidelity at the highest cost. The original encode->decode is the
BASELINE; the optimized decode must beat it on mean-abs-error or the run is a
no-op. Both numbers are measured and printed (the L0 score = held-out MAE).

Autograd vs ComfyUI: ComfyUI executes the whole prompt under
`torch.inference_mode()`, which blocks autograd three ways - each fixed here:
  1. `vae.decode` itself is non-differentiable  -> differentiate through the RAW
     `vae.first_stage_model.decode` instead (calibrated to the real decode's
     value space by a scalar affine, so it stays VAE-agnostic).
  2. tensors born during execution are "inference tensors" autograd won't touch
     -> run the loop under `inference_mode(False)+enable_grad()` and rebuild z /
     target as fresh normal tensors via a numpy round-trip.
  3. the VAE *weights* are themselves inference tensors (loaded under
     inference_mode) -> `_detaint_decoder` swaps each tainted param/buffer for an
     equal-valued normal clone for the duration of the loop, then RESTORES the
     originals (the model is shared with ComfyUI - leaving it swapped corrupts
     later decodes and mutates the user's cached VAE).
The differentiable decode matches vae.decode exactly via the VAE's own
process_output; honest scoring/display always use the real `vae.decode`.
"""

import time

import torch
import torch.utils.checkpoint as _ckpt

from ..common.image_utils import _resize_long_edge, _to_tensor, _to_pil
from ..common.visualize import (
    _label_panel, _diff_to_sil_tensor, _diff_to_hard_sil_tensor, _pad_batch,
)


def _mae_rms(a, b):
    """Mean-abs-error and RMS between two [H,W,C] float-0..1 tensors (the L0 score)."""
    d = (a - b).abs()
    return float(d.mean()), float((d * d).mean() ** 0.5)


def _loss(recon, target, loss_type):
    diff = recon - target
    if loss_type == "l2":
        return (diff * diff).mean()
    if loss_type == "l1+l2":
        return diff.abs().mean() + (diff * diff).mean()
    return diff.abs().mean()  # "l1"


def _decode_rgb(vae, z):
    """The REAL decode (vae.decode) -> [1,H,W,C], RGB only. Used for honest
    scoring/display. Runs under ComfyUI's own no_grad, so NOT differentiable."""
    out = vae.decode(z)
    return out[:, :, :, :3]


def _fsm_device_dtype(vae):
    """Device+dtype the inner autoencoder's params actually live on right now."""
    p = next(vae.first_stage_model.parameters())
    return p.device, p.dtype


def _detaint_decoder(model, upcast_fp32=True):
    """ComfyUI loads VAE weights under torch.inference_mode(), so the params are
    'inference tensors' autograd refuses to save for backward. We cannot mutate
    them in place (`p.data = ...` bumps a version counter inference tensors lack);
    instead REPLACE each tainted param/buffer object with a normal clone (clone
    must run with inference_mode OFF). Floating tensors are upcast to fp32 when
    upcast_fp32: a good VAE's round-trip error is ~0.3%, smaller than fp16/bf16
    gradient noise, so optimizing in half precision makes no progress - fp32 gives
    the gradient loop clean signal. Restored to original dtype afterward.

    TEMPORARY: returns restore() that puts the original objects back. Must restore
    before any further vae.decode - the live model is shared with ComfyUI's
    ModelPatcher; leaving it swapped corrupts later decodes and mutates the cache."""
    saved = []

    def _norm(t):
        c = t.clone()
        return c.float() if (upcast_fp32 and c.is_floating_point()) else c

    with torch.inference_mode(False), torch.no_grad():
        for m in model.modules():
            for name, p in list(m._parameters.items()):
                if p is not None and p.is_inference():
                    saved.append(("p", m, name, p))
                    m._parameters[name] = torch.nn.Parameter(
                        _norm(p), requires_grad=p.requires_grad)
            for name, buf in list(m._buffers.items()):
                if buf is not None and buf.is_inference():
                    saved.append(("b", m, name, buf))
                    m._buffers[name] = _norm(buf)

    def restore():
        for kind, m, name, orig in saved:
            if kind == "p":
                m._parameters[name] = orig
            else:
                m._buffers[name] = orig
    return restore


def _calibrate_affine(raw_bhwc, ref_bhwc):
    """Residual scalar affine (a,b) so the differentiable decode lands exactly on
    the real vae.decode value space: ref ~= a*raw + b. When process_output is
    applied it should come out ~ (1, 0); it only matters if process_output is
    missing/partial. Computed once per frame, no grad."""
    raw = raw_bhwc.detach().flatten().float()
    ref = ref_bhwc.detach().flatten().float()
    rm, fm = raw.mean(), ref.mean()
    var = ((raw - rm) ** 2).mean()
    if float(var) < 1e-12:
        return 1.0, 0.0
    a = (((raw - rm) * (ref - fm)).mean() / var)
    b = fm - a * rm
    return float(a), float(b)


def _fsm_decode_rgb(vae, z, dev, dt, a, b, use_ckpt=False):
    """DIFFERENTIABLE decode via the raw nn.Module first_stage_model.decode + the
    VAE's own process_output (ComfyUI's vae.decode wrapper blocks autograd; this
    path does not). process_output is what makes this match vae.decode EXACTLY -
    a crude scalar-affine proxy has more error than a good VAE's round-trip, so it
    diverges. Returns [1,H,W,C] float RGB. The residual affine (a,b) only corrects
    a leftover gap if process_output is absent.

    use_ckpt wraps the decode in gradient checkpointing: backward recomputes the
    decoder forward instead of storing all of its (high-res) activations, which is
    what makes per-image optimization fit in VRAM."""
    zz = z.to(dev, dt)
    dec = vae.first_stage_model.decode
    if use_ckpt and zz.requires_grad:
        raw = _ckpt.checkpoint(dec, zz, use_reentrant=False)
    else:
        raw = dec(zz)
    po = getattr(vae, "process_output", None)
    if callable(po):
        raw = po(raw)  # raw -> pixel space, exactly as vae.decode does (BCHW)
    if raw.ndim == 4 and raw.shape[1] in (1, 3, 4) and raw.shape[-1] not in (3, 4):
        raw = raw.movedim(1, -1)  # BCHW (raw model) -> BHWC (comfy convention)
    raw = raw[..., :3].float()
    return a * raw + b


def _optimize_one(vae, target_bhwc, steps, lr, loss_type, patience, fp32_grad, log_prefix):
    """Run Adam on the latent for one frame. Returns (baseline_rgb, optimized_rgb,
    best_z, baseline_mae, optimized_mae, baseline_rms, optimized_rms, steps_run)."""
    # Encode once (no grad) to get the starting latent + the baseline decode.
    # This call also pulls the model onto its device, so grab device/dtype after.
    with torch.no_grad():
        z0 = vae.encode(target_bhwc)
        baseline = _decode_rgb(vae, z0).clamp(0, 1)

    target = target_bhwc[:, :, :, :3]
    base_mae, base_rms = _mae_rms(baseline[0], target[0])

    dev, native_dt = _fsm_device_dtype(vae)
    # fp32 gives clean gradients but ~2x the VRAM; let the caller drop to native
    # dtype to fit. Gradient checkpointing (below) is what keeps either in budget.
    proxy_dt = torch.float32 if fp32_grad else native_dt

    # Rebuild the latent + target as brand-new normal tensors (numpy round-trip)
    # so no inference-mode taint from the ambient prompt execution clings to them.
    z0_np = z0.detach().to(torch.float32).cpu().numpy()
    target_np = target.detach().to(torch.float32).cpu().numpy()

    best_loss, best_step, stale = float("inf"), 0, 0
    best_z_np = z0_np  # falls back to the un-optimized latent if nothing improves
    traj = []  # proxy loss per step, for the diagnostic line

    # Detaint the decoder so autograd can save it for backward (optionally upcast
    # to fp32), then ALWAYS restore it (finally) so the live ComfyUI VAE is left
    # untouched and the post-loop vae.decode matches the baseline decode exactly.
    restore = _detaint_decoder(vae.first_stage_model, upcast_fp32=fp32_grad)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        # Calibrate the residual affine against the real decode at z0 (~identity
        # once process_output is applied), using the detainted decoder.
        with torch.inference_mode(False), torch.no_grad():
            raw0 = _fsm_decode_rgb(vae, torch.from_numpy(z0_np), dev, proxy_dt, 1.0, 0.0)
        a, b = _calibrate_affine(raw0, baseline.to(raw0.device))

        # The loop must escape ComfyUI's torch.inference_mode() AND re-enable grad.
        with torch.inference_mode(False), torch.enable_grad():
            z = torch.from_numpy(z0_np).clone().requires_grad_(True)
            target_t = torch.from_numpy(target_np)

            # Backtracking / trust-region descent: a good VAE's loss valley around
            # z0 is narrow, so a fixed lr overshoots it almost every frame. Keep the
            # best latent; when it plateaus, REVERT to best, halve the step, restart
            # Adam. This adapts the step size per frame instead of guessing one lr.
            cur_lr = float(lr)
            lr_floor = float(lr) * (0.5 ** 7)  # ~1/128 of the start, then give up
            plateau = max(2, int(patience)) if patience else 5
            opt = torch.optim.Adam([z], lr=cur_lr)
            no_improve = 0
            checked_grad = False

            for step in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                recon = _fsm_decode_rgb(vae, z, dev, proxy_dt, a, b, use_ckpt=True)
                if not checked_grad:
                    if not recon.requires_grad:
                        raise RuntimeError(
                            "decode output does not depend on the latent (no grad) "
                            "- cannot optimize. (L1 calibration / L2 companding do "
                            "not need grad; use those.)")
                    checked_grad = True
                tgt = target_t.to(recon.device, recon.dtype)
                loss = _loss(recon, tgt, loss_type)

                # Score the latent we just evaluated (before this step mutates it).
                lv = float(loss.detach())
                traj.append(lv)
                if lv < best_loss - 1e-7:
                    best_loss, best_z_np, best_step = (
                        lv, z.detach().to(torch.float32).cpu().numpy(), step)
                    no_improve = 0
                else:
                    no_improve += 1

                # Plateaued -> shrink the step and restart from the best latent.
                if no_improve >= plateau:
                    cur_lr *= 0.5
                    if cur_lr < lr_floor:
                        break  # step size exhausted -> converged (or no headroom)
                    with torch.no_grad():
                        z.copy_(torch.from_numpy(best_z_np).to(z.device, z.dtype))
                    opt = torch.optim.Adam([z], lr=cur_lr)
                    no_improve = 0
                    continue  # recompute cleanly at z=best with the smaller step

                try:
                    loss.backward()
                except RuntimeError as e:
                    if "inference" in str(e).lower():
                        raise RuntimeError(
                            "Backward hit an inference tensor this VAE's decoder "
                            "uses but does not register as a parameter/buffer (so "
                            "the param-detaint missed it). This decoder needs a "
                            "full deep-copy out of inference mode to optimize "
                            f"through. Original: {e}") from e
                    raise
                opt.step()
    finally:
        restore()

    # Diagnostic: proxy-loss trajectory tells whether the loop overshot (loss rose
    # off step 0), made progress (fell), or sat flat (no headroom / dead gradient).
    if traj:
        print(f"{log_prefix} proxy loss: init={traj[0]:.6f} "
              f"min={min(traj):.6f}@{traj.index(min(traj))} "
              f"final={traj[-1]:.6f} ({len(traj)} steps)")

    # Rebuild best_z as a NORMAL tensor (we are back under ambient inference_mode
    # here) so the LATENT we hand downstream carries no inference taint, then score
    # it against the REAL vae.decode (now using the restored original weights).
    with torch.inference_mode(False):
        best_z = torch.from_numpy(best_z_np).clone()
    with torch.no_grad():
        optimized = _decode_rgb(vae, best_z).clamp(0, 1)
    opt_mae, opt_rms = _mae_rms(optimized[0], target[0])

    # Safety: the proxy minimizes ~the real loss, but a residual gap can still pick
    # a latent that decodes WORSE than the VAE's own guess. Never regress - fall
    # back to the baseline latent so the node is monotone-safe.
    if opt_mae > base_mae:
        print(f"{log_prefix} no real-decode improvement "
              f"(opt MAE {opt_mae:.5f} > baseline {base_mae:.5f}); kept baseline")
        with torch.inference_mode(False):
            best_z = torch.from_numpy(z0_np).clone()
        optimized, opt_mae, opt_rms, best_step = baseline, base_mae, base_rms, 0

    return (baseline[0], optimized[0], best_z, base_mae, opt_mae, base_rms, opt_rms, best_step)


def _opt_strip(orig, baseline, optimized, diff_amplify, blur_sigma, sil_thresh, sil_fill):
    """ORIGINAL | BASELINE | OPTIMIZED | DIFF(optimized) panels + optimized silhouette."""
    h = min(orig.shape[0], baseline.shape[0], optimized.shape[0])
    w = min(orig.shape[1], baseline.shape[1], optimized.shape[1])
    orig, baseline, optimized = orig[:h, :w, :], baseline[:h, :w, :], optimized[:h, :w, :]

    diff = ((orig - optimized).abs() * float(diff_amplify)).clamp(0, 1)
    sil = _diff_to_sil_tensor(diff, blur_sigma, sil_thresh, sil_fill)
    hard_sil = _diff_to_hard_sil_tensor(diff, blur_sigma, sil_fill)
    strip = torch.cat([
        _label_panel(orig, "ORIGINAL (target)"),
        _label_panel(baseline, "BASELINE (encode->decode)"),
        _label_panel(optimized, "OPTIMIZED (latent refit)"),
        _label_panel(diff, "DIFF vs OPTIMIZED - bright = residual loss"),
        _label_panel(hard_sil, "HARD SILHOUETTE - white = strongest kept detail"),
    ], dim=1)
    return strip, sil, hard_sil


def _is_oom(e):
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or \
        ("out of memory" in str(e).lower())


def run_latent_optimize(vae, image, target_resolution, steps, lr, loss_type,
                        patience, fp32_grad, diff_amplify, blur_sigma, sil_thresh, sil_fill):
    strips, sils, hard_sils, opt_latents, lines = [], [], [], [], []
    t0 = time.time()
    for i in range(int(image.shape[0])):
        pil = _resize_long_edge(_to_pil(image[i]), target_resolution)
        px = _to_tensor(pil)
        prefix = f"[vae-rt-opt] frame {i}"
        try:
            (baseline, optimized, best_z, base_mae, opt_mae,
             base_rms, opt_rms, ran) = _optimize_one(
                vae, px[:, :, :, :3], steps, lr, loss_type, patience, fp32_grad, prefix)
        except RuntimeError as e:
            if _is_oom(e):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    "VAE latent-optimize ran out of VRAM. Backprop through a full "
                    "decode is memory-heavy. Try, in order: lower target_resolution "
                    f"(was {target_resolution}); turn off fp32_grad; reduce steps. "
                    f"Original: {e}") from e
            raise

        strip, sil, hard_sil = _opt_strip(
            px[0], baseline, optimized,
            diff_amplify, blur_sigma, sil_thresh, sil_fill)
        strips.append(strip)
        sils.append(sil)
        hard_sils.append(hard_sil)
        # The optimized latent IS the result - decode(best_z) is what we scored.
        # Re-encoding the pixels would throw the optimization away.
        opt_latents.append(best_z.detach().float().cpu())

        drop = (1 - opt_mae / base_mae) * 100 if base_mae > 0 else 0.0
        line = (f"frame {i}: MAE {base_mae:.5f} -> {opt_mae:.5f} ({drop:+.1f}%)  "
                f"RMS {base_rms:.5f} -> {opt_rms:.5f}  ({ran} steps)")
        print(f"[vae-rt-opt] {line}")
        lines.append(line)

    dt = time.time() - t0
    samples = torch.cat(opt_latents, dim=0) if opt_latents else torch.zeros(0)
    status = (f"Latent-optimized {len(strips)} image(s) in {dt:.1f}s "
              f"[loss={loss_type}, lr={lr}, steps<={steps}]\n" + "\n".join(lines))
    print(f"[vae-rt-opt] done: {len(strips)} image(s), {dt:.1f}s")
    return (_pad_batch(strips), _pad_batch(sils), _pad_batch(hard_sils),
            {"samples": samples}, status)
