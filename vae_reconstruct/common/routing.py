"""Shared routing contract for the Router front-end and the three scan nodes.

The Router emits a `mode` string plus per-mode path strings; each scan node
takes an optional `mode` input and only does real work when that mode matches
its own kind (every node wired to the Router still EXECUTES - ComfyUI has no
conditional skip - so non-matching nodes return a blank passthrough instead).
When `mode` is empty (node used standalone, no Router wired) the node runs.
"""

import torch

MODE_SINGLE = "single image"
MODE_FOLDER = "image folder"
MODE_LATENT = "latent cache"
MODES = [MODE_SINGLE, MODE_FOLDER, MODE_LATENT]


def is_skipped(mode, my_mode):
    """True if a mode was routed in and it is NOT this node's mode."""
    return bool(mode) and mode != my_mode


def blank_result(msg, image_outputs=2):
    """Standard image blanks plus status for a skipped / empty node."""
    blank = torch.zeros(1, 16, 16, 3)
    return tuple(blank for _ in range(image_outputs)) + (msg,)
