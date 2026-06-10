"""Highlight De-Clip (color bleed).

Single-knob node. Selects blown-out / clipped highlights by tonal value and bleeds the
surrounding color into them via push-pull (normalized-convolution) diffusion, destroying
the flat clipped white and replacing it with neighbouring tone.

IMAGE in -> node -> IMAGE out. Only control is `strength`.
"""

import torch
import torch.nn.functional as F


def _smoothstep(lo, hi, x):
    """Hermite smoothstep. lo<hi assumed; returns 0..1 with a soft edge."""
    t = torch.clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _make_blur_kernel(channels, device, dtype, radius=2):
    """Separable-ish box blur baked into a single (channels,1,k,k) grouped kernel."""
    k = radius * 2 + 1
    kernel = torch.ones((channels, 1, k, k), device=device, dtype=dtype)
    kernel /= (k * k)
    return kernel


class HighlightDeclip:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "strength": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "0 = no change, 1 = fully replace clipped highlights with surrounding color",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "lora_tester"

    def run(self, image, strength):
        if strength <= 0.0:
            return (image,)

        # ComfyUI IMAGE: (B, H, W, C) float32 in [0,1]. Work in (B, C, H, W).
        x = image.permute(0, 3, 1, 2).contiguous().float()
        B, C, H, W = x.shape

        # Keep alpha aside if present; process RGB only.
        if C >= 4:
            alpha = x[:, 3:, :, :]
            rgb = x[:, :3, :, :]
        else:
            alpha = None
            rgb = x[:, :3, :, :] if C >= 3 else x.expand(-1, 3, -1, -1)

        device, dtype = rgb.device, rgb.dtype

        # 1) Luminance.
        lum = (0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3])

        # 2) Highlight selection. strength widens the tonal grab downward from pure white.
        t0 = 1.0 - 0.6 * float(strength)
        mask = _smoothstep(t0, 1.0, lum)  # (B,1,H,W) soft 0..1

        # 3) Push-pull diffusion fill. Holes = selected highlights.
        hole = mask >= 0.5                       # (B,1,H,W) bool
        known = (~hole).to(dtype)                # 1 where we trust the color
        filled = rgb * known                     # zero out holes
        w = known.clone()                        # validity weight

        color_kernel = _make_blur_kernel(3, device, dtype, radius=2)
        weight_kernel = _make_blur_kernel(1, device, dtype, radius=2)
        eps = 1e-6

        hole3 = hole.expand(-1, 3, -1, -1)
        for _ in range(64):
            if not bool(hole.any()):
                break
            num = F.conv2d(filled, color_kernel, padding=2, groups=3)
            den = F.conv2d(w, weight_kernel, padding=2)
            avg = num / (den + eps)

            fillable = hole & (den > eps)        # (B,1,H,W)
            if not bool(fillable.any()):
                break
            fillable3 = fillable.expand(-1, 3, -1, -1)
            filled = torch.where(fillable3, avg, filled)
            w = torch.where(fillable, torch.ones_like(w), w)
            hole = hole & ~fillable

        # 4) Blend back. Soft mask (already strength-widened) controls how much white dies.
        out_rgb = rgb * (1.0 - mask) + filled * mask

        if alpha is not None:
            out = torch.cat([out_rgb, alpha], dim=1)
        else:
            out = out_rgb

        out = out.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
        return (out,)


if __name__ == "__main__":
    # Self-test: colored field with a pure-white clipped patch. After de-clip the patch
    # center must no longer be ~1.0 and must shift toward the surrounding color.
    H = W = 64
    img = torch.zeros((1, H, W, 3))
    img[..., 0] = 0.2   # reddish field
    img[..., 1] = 0.4
    img[..., 2] = 0.6
    img[:, 24:40, 24:40, :] = 1.0  # clipped white patch

    node = HighlightDeclip()
    (out,) = node.run(img, strength=1.0)

    cx, cy = 32, 32
    before = img[0, cy, cx].tolist()
    after = out[0, cy, cx].tolist()
    field = img[0, 0, 0].tolist()
    print("patch center before:", before)
    print("patch center after :", after)
    print("surrounding field  :", field)

    assert max(after) < 0.99, "patch still clipped white"
    # Should have moved toward the field color (blue channel highest, red lowest).
    assert after[2] > after[0], "did not pick up surrounding color ordering"
    # strength=0 must be identity.
    (ident,) = node.run(img, strength=0.0)
    assert torch.equal(ident, img), "strength=0 not identity"
    print("OK: clipped white replaced by neighbour color; strength=0 is identity.")
