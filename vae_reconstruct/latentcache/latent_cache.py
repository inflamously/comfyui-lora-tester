"""Source-image discovery & matching, plus safetensors latent reading.

A dataset root holds many child folders that each reuse names like 1.png,
2.png. Flattening every image into one list makes a cache's prefix match the
wrong child's '1.png'. So matching is SCOPED to each cache file's own folder:
ai-toolkit writes caches to <dataset>/_latent_cache/, images sit in <dataset>/
(or beside the cache). We only look there, never across siblings.
"""

from pathlib import Path

import torch

from ..common.image_utils import IMAGE_EXTS

try:
    from safetensors import safe_open
except Exception:
    safe_open = None


def _images_in_dir(d):
    """Image Paths DIRECTLY in directory d (non-recursive, sorted)."""
    out = []
    try:
        if Path(d).is_dir():
            for p in sorted(Path(d).iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    out.append(p)
    except OSError:
        pass
    return out


def _scope_dirs_for_cache(lpath, latent_root=None, input_root=None):
    """Folders to search for a cache file's SOURCE image, tightest first:
    the dataset folder (parent of `_latent_cache`), then the cache's own folder,
    then the same relative subpath under a separate image root if given."""
    dirs, seen = [], set()

    def add(d):
        if not d:
            return
        d = Path(d)
        if str(d) not in seen and d.is_dir():
            seen.add(str(d))
            dirs.append(d)

    p = lpath.parent
    base = p.parent if p.name == "_latent_cache" else p
    add(base)  # <dataset>/  -> the real images (..\ from _latent_cache)
    add(p)     # cache sitting directly beside the images
    if input_root and latent_root:  # mirrored image tree under a separate root
        try:
            add(Path(input_root) / base.relative_to(latent_root))
        except (ValueError, OSError):
            pass
    return dirs


def _match_by_prefix(cache_stem, images):
    """ai-toolkit cache name is '{image_basename_no_ext}_{hash}', so the source is
    the image whose stem is the longest one with cache_stem == stem + '_' + ... .
    Case-sensitive first, then case-insensitive fallback (Windows-friendly)."""
    best = None
    for p in images:
        st = p.stem
        if cache_stem.startswith(st + "_") and (best is None or len(st) > len(best[0])):
            best = (st, p)
    if best:
        return best[1]
    cs = cache_stem.lower()
    for p in images:
        st = p.stem.lower()
        if cs.startswith(st + "_") and (best is None or len(st) > len(best[0])):
            best = (st, p)
    return best[1] if best else None


def _read_meta(path):
    """(keys, metadata_dict) for a safetensors file; ([], {}) if unavailable."""
    if safe_open is None:
        return [], {}
    try:
        with safe_open(str(path), framework="pt") as f:
            return list(f.keys()), (f.metadata() or {})
    except Exception:
        return [], {}


def _extract_latent(state_dict, latent_key=""):
    """Pull the latent tensor from a loaded safetensors dict."""
    if latent_key:
        if latent_key not in state_dict:
            raise KeyError(f"key '{latent_key}' not present; keys: {list(state_dict.keys())}")
        return state_dict[latent_key]
    candidates = [(k, v) for k, v in state_dict.items()
                  if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() in (3, 4)]
    if not candidates:
        raise ValueError(f"no latent-like tensor; keys: {list(state_dict.keys())}")
    for k, v in candidates:
        if "latent" in k.lower():
            return v
    return candidates[0][1]
