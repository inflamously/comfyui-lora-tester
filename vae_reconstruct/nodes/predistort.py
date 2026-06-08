"""Node: VAE Reconstruct - Predistort Correct (Spec L1 / Approach A).

Takes one IMAGE (wire a Load Image node in), measures the VAE's deterministic
per-channel transfer on it, then PREDISTORTS the input so the encode->decode
round-trip lands back on the original. Outputs the ORIGINAL | BASELINE |
CORRECTED | DIFF strip, the predistorted input (feed it forward), and a status
with per-channel fit + before/after MAE.

Unlike the latent-optimize node, this uses NO gradients and NO per-image search -
just a measured curve applied as a lookup. Cheap, reusable, and it directly
implements the "dampen the highlights the VAE will crush" idea (curve mode).

Design: this node does NOT load a VAE. Wire ComfyUI's "Load VAE" node into `vae`.
"""

from ..modes.predistort import run_predistort


class VAEReconstructPredistort:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "target_resolution": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 16,
                    "tooltip": "Long edge is resized to this (dims rounded to a VAE-safe multiple). 0 = keep native size."}),
                "fit_mode": (["curve", "linear"], {"default": "curve",
                    "tooltip": "curve = monotone per-channel LUT (catches the highlight knee); linear = per-channel slope/intercept only."}),
                "curve_bins": ("INT", {"default": 24, "min": 4, "max": 256, "step": 1,
                    "tooltip": "Bins for the curve LUT (ignored for linear). More bins = finer transfer, noisier on small images."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                    "tooltip": "Correction gain. 1 = exact measured inverse; >1 OVERCORRECTS (more aggressive); <1 gentler; 0 = original input."}),
                "safe_revert": ("BOOLEAN", {"default": True,
                    "tooltip": "Fall back to baseline if the correction doesn't lower round-trip MAE. Turn OFF to force the aggressive result through (e.g. high strength) even if MAE rises."}),
                "sweep": ("BOOLEAN", {"default": False,
                    "tooltip": "Search a range of strengths and auto-pick the lowest-MAE one per image. Costs one extra round-trip per step. Ignores the single 'strength' above when on."}),
                "sweep_min": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05,
                    "tooltip": "Sweep start strength."}),
                "sweep_max": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 4.0, "step": 0.05,
                    "tooltip": "Sweep end strength (inclusive)."}),
                "sweep_step": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 2.0, "step": 0.01,
                    "tooltip": "Sweep step. (max-min)/step round-trips per image; capped at 200."}),
                "diff_amplify": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 50.0, "step": 0.5}),
                "blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 50.0, "step": 0.5}),
                "sil_thresh": ("INT", {"default": -1, "min": -1, "max": 255, "step": 1}),
                "sil_fill": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("previews", "silhouettes", "hard_silhouettes",
                    "predistorted", "status")
    FUNCTION = "run"
    CATEGORY = "dataset/qa/optimize"

    def run(self, vae, image, target_resolution, fit_mode, curve_bins, strength,
            safe_revert, sweep, sweep_min, sweep_max, sweep_step,
            diff_amplify, blur_sigma, sil_thresh, sil_fill):
        return run_predistort(vae, image, target_resolution, fit_mode, curve_bins,
                              strength, safe_revert, sweep, sweep_min, sweep_max,
                              sweep_step, diff_amplify, blur_sigma, sil_thresh, sil_fill)
