"""Node: VAE Reconstruct - Latent Optimize (Spec L3 / Approach C).

Takes one IMAGE already in the graph (wire a Load Image node in) and, per frame,
runs Adam on the VAE latent to minimize ||decode(z) - original||. Outputs the
ORIGINAL | BASELINE | OPTIMIZED | DIFF strip, the optimized latent (re-encoded so
it is usable downstream), and a status with before/after MAE/RMS (the L0 score).

This is the per-image fidelity-ceiling path: max quality, higher cost, not a
reusable curve. The baseline encode->decode is the bar to beat; the console
prints the % MAE reduction so a no-op run is obvious.

Design: this node does NOT load a VAE. Wire ComfyUI's "Load VAE" node into the
`vae` input. ComfyUI runs prompts under torch.inference_mode(), which blocks
autograd; the work fn escapes that (inference_mode(False) + raw first_stage_model
decode) so the latent can be optimized. See modes/optimize.py.
"""

from ..modes.optimize import run_latent_optimize


class VAEReconstructOptimize:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "target_resolution": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 16,
                    "tooltip": "Long edge is resized to this (dims rounded to a VAE-safe multiple). 0 = keep native size."}),
                "steps": ("INT", {"default": 60, "min": 1, "max": 500, "step": 1,
                    "tooltip": "Max optimizer steps on the latent. Backtracking restarts consume some, so allow headroom (~60)."}),
                "lr": ("FLOAT", {"default": 0.05, "min": 0.0001, "max": 1.0, "step": 0.001,
                    "tooltip": "Starting Adam step on the latent. Auto-halves on plateau (backtracking), so this is just the upper bound - a too-high start self-corrects."}),
                "loss_type": (["l1", "l2", "l1+l2"], {"default": "l1",
                    "tooltip": "Pixel loss minimized. l1 = robust mean-abs; l2 = penalize big errors harder."}),
                "patience": ("INT", {"default": 5, "min": 0, "max": 200, "step": 1,
                    "tooltip": "Plateau window: steps with no improvement before halving the step size and reverting to the best latent. The run ends once the step size is exhausted. 0 = default (5)."}),
                "fp32_grad": ("BOOLEAN", {"default": True,
                    "tooltip": "Optimize in fp32 for clean gradients (a good VAE's error is below fp16 noise). Uses ~2x VRAM - turn OFF if you hit out-of-memory."}),
                "diff_amplify": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 50.0, "step": 0.5}),
                "blur_sigma": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 50.0, "step": 0.5}),
                "sil_thresh": ("INT", {"default": -1, "min": -1, "max": 255, "step": 1}),
                "sil_fill": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "LATENT", "STRING")
    RETURN_NAMES = ("previews", "silhouettes", "hard_silhouettes",
                    "optimized_latent", "status")
    FUNCTION = "run"
    CATEGORY = "dataset/qa/optimize"

    def run(self, vae, image, target_resolution, steps, lr, loss_type,
            patience, fp32_grad, diff_amplify, blur_sigma, sil_thresh, sil_fill):
        return run_latent_optimize(vae, image, target_resolution, steps, lr,
                                   loss_type, patience, fp32_grad, diff_amplify,
                                   blur_sigma, sil_thresh, sil_fill)
