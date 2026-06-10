"""Interactive lora culling node.

Generates a labeled grid (rows = loras in a folder, columns = caption prompts)
and registers a pending pick. The browser shows clickable thumbnails after the
run finishes; confirming the pick moves the loras the user did NOT keep into a
sibling ``trash/`` folder via an HTTP endpoint — execution is never blocked.
Re-running on the shrunken folder iterates the cull; once
``len(loras) <= min_count`` the node stops offering picks and just returns the
survivor grid.

The pick UI lives on the node itself (web/js/lora_picker.js) and polls
``/lora_picker/pending``; ``/lora_picker/`` serves a standalone fallback page.
"""

import shutil
from pathlib import Path

import torch
from aiohttp import web

import comfy.model_management as mm
import nodes
from comfy.samplers import KSampler
from comfy.sd import load_lora_for_models
from nodes import common_ksampler
from server import PromptServer

from .common import decode_samples, downscale, get_lora_subfolders, label_image, load_lora_cached

THUMBNAIL_SIZE = 256

# unique_id -> {"folder": str, "files": list[str], "names": list[str],
#               "min_count": int, "payload": dict}
_pending: dict[str, dict] = {}

# unique_id -> list[str] of surviving lora names once culling is complete
_finished: dict[str, list] = {}


def _trash_unpicked(folder: Path, all_files: list[Path], keep_names: set[str]):
    trash = folder / "trash"
    trash.mkdir(exist_ok=True)
    moved = []
    for p in all_files:
        if p.name in keep_names:
            continue
        if not p.exists():
            print(f"[LoraPicker] {p.name} already gone, skipping.")
            continue
        dest = trash / p.name
        i = 1
        while dest.exists():
            dest = trash / f"{p.stem}_{i}{p.suffix}"
            i += 1
        try:
            shutil.move(str(p), str(dest))
            moved.append(p.name)
        except OSError as e:
            print(f"[LoraPicker] Could not move {p.name} to trash: {e}")
    return moved


@PromptServer.instance.routes.post("/lora_picker/select")
async def _lora_picker_select(request):
    data = await request.json()
    uid = str(data.get("node_id"))
    entry = _pending.get(uid)
    if entry is None:
        return web.json_response({"ok": False, "error": "no pending pick"}, status=404)

    keep = data.get("keep")  # list[str] of lora filenames, or None => keep all
    if keep is None:
        _pending.pop(uid, None)
        print("[LoraPicker] Keep all; nothing trashed.")
        return web.json_response({"ok": True, "moved": [], "kept": entry["names"]})

    keep_set = set(keep) & set(entry["names"])
    if len(keep_set) < entry["min_count"]:
        return web.json_response(
            {"ok": False, "error": f"Must keep at least {entry['min_count']} loras, got {len(keep_set)}."},
            status=400,
        )

    moved = _trash_unpicked(Path(entry["folder"]), [Path(f) for f in entry["files"]], keep_set)
    _pending.pop(uid, None)
    print(f"[LoraPicker] Kept {len(keep_set)}, trashed {len(moved)}: {moved}")
    return web.json_response({"ok": True, "moved": moved, "kept": sorted(keep_set)})


@PromptServer.instance.routes.get("/lora_picker/pending")
async def _lora_picker_pending(request):
    # Polled by the node widget and the standalone page; websocket custom
    # events are rejected by some frontends, so polling is the only channel.
    return web.json_response({
        "pending": [entry["payload"] for entry in _pending.values()],
        "finished": [{"node_id": uid, "remaining": names} for uid, names in _finished.items()],
    })


@PromptServer.instance.routes.get("/lora_picker/")
async def _lora_picker_page(request):
    # Standalone picker UI; works even if the ComfyUI frontend extension fails to load.
    return web.FileResponse(Path(__file__).parent / "picker_page.html")


@PromptServer.instance.routes.get("/lora_picker/picker_grid.js")
async def _lora_picker_grid_js(request):
    # Shared grid module, also imported by the node widget via the extension
    # mount. Explicit content type: FileResponse mimetype guessing can yield
    # text/plain, which browsers reject for ES modules.
    path = Path(__file__).parent.parent / "web" / "js" / "picker_grid.js"
    return web.Response(text=path.read_text(encoding="utf-8"), content_type="application/javascript")


def _picker_url() -> str:
    port = getattr(PromptServer.instance, "port", None) or 8188
    return f"http://127.0.0.1:{port}/lora_picker/"


class LoraPicker:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "negative": ("CONDITIONING",),
                "folder_path": (get_lora_subfolders(),),
                "captions": ("STRING", {"default": "a portrait photo\na full body shot\na detailed close-up", "multiline": True,
                                        "tooltip": "One prompt per line. Each line becomes one grid column per LoRA."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05,
                                       "tooltip": "LoRA strength applied to model and CLIP for every sample."}),
                "min_count": ("INT", {"default": 3, "min": 1, "max": 5,
                                      "tooltip": "Stop culling once this many LoRAs remain. At or below this count the picker is skipped and nothing is trashed."}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "The Classifier-Free Guidance scale balances creativity and adherence to the prompt. Higher values result in images more closely matching the prompt however too high values will negatively impact quality."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000,
                                  "tooltip": "The number of steps used in the denoising process."}),
                "latent_image": ("LATENT", {"tooltip": "The latent image to denoise."}),
                "sampler_name": (KSampler.SAMPLERS, {
                    "tooltip": "The algorithm used when sampling, this can affect the quality, speed, and style of the generated output."}),
                "scheduler": (KSampler.SCHEDULERS,
                              {"tooltip": "The scheduler controls how noise is gradually removed to form the image."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("grid_image", "loras")
    FUNCTION = "pick"
    OUTPUT_NODE = True
    CATEGORY = "lora_tester"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")  # NaN != NaN -> always re-executes on re-queue

    def __init__(self):
        self.lora_checkpoints = {}

    def _parse_captions(self, captions: str):
        lines = [line.strip() for line in captions.splitlines() if line.strip()]
        if not lines:
            raise ValueError("No captions provided. Enter one prompt per line.")
        return lines

    def _encode_caption(self, clip, text: str):
        tokens = clip.tokenize(text)
        if hasattr(clip, "encode_from_tokens_scheduled"):
            return clip.encode_from_tokens_scheduled(tokens)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        return [[cond, {"pooled_output": pooled}]]

    def _save_previews(self, raw_images: list, labeled_images: list) -> list[dict]:
        """Save a 256px thumb and the labeled full-res image per caption.

        Returns one ``{"thumb": ref, "full": ref}`` pair per caption so the UI
        can show small grid cells but a full-resolution hover preview.
        """
        previewer = nodes.PreviewImage()
        refs = []
        # Save one by one: images of differently sized sources may not stack.
        for raw, labeled in zip(raw_images, labeled_images):
            thumb = previewer.save_images(downscale(raw, THUMBNAIL_SIZE).unsqueeze(0),
                                          filename_prefix="lora_picker")
            full = previewer.save_images(labeled.unsqueeze(0), filename_prefix="lora_picker_full")
            refs.append({"thumb": thumb["ui"]["images"][0], "full": full["ui"]["images"][0]})
        return refs

    def pick(self, model, clip, vae, negative, folder_path, captions, strength, min_count,
             cfg, steps, latent_image, sampler_name, scheduler, seed, unique_id=None):
        folder = Path(folder_path)
        lora_files = sorted(p for p in folder.glob("*.safetensors") if p.is_file())
        if not lora_files:
            raise Exception("No LoRAs found in the specified folder.")

        caption_lines = self._parse_captions(captions)
        conds = [self._encode_caption(clip, line) for line in caption_lines]

        total_loras = len(lora_files)
        row_tensors = {}  # lora name -> horizontally concatenated row tensor
        row_images = {}   # lora name -> list of per-caption {thumb, full} refs

        for i, lora_file in enumerate(lora_files):
            print(f"\n[LoraPicker] Processing LoRA {i + 1}/{total_loras}: {lora_file.name}")
            mm.throw_exception_if_processing_interrupted()
            lora = load_lora_cached(self.lora_checkpoints, str(lora_file))
            current_row = []
            raw_images = []
            full_images = []

            for j, positive in enumerate(conds):
                print(f"  -> Generating caption {j + 1}/{len(conds)}: {caption_lines[j][:60]}")
                lora_patched_model, lora_patched_clip = load_lora_for_models(model, clip, lora, strength, strength)
                samples = common_ksampler(lora_patched_model, seed, steps,
                                          cfg, sampler_name, scheduler, positive, negative, latent_image,
                                          denoise=1)

                images = decode_samples(vae, samples[0]).cpu()
                raw_images.append(images[0])
                labeled = torch.stack([
                    label_image(image, f"{lora_file.name} | {caption_lines[j][:40]}")
                    for image in images
                ])
                full_images.append(labeled[0])
                current_row.append(labeled)

            row_tensors[lora_file.name] = torch.cat(current_row, dim=2)
            row_images[lora_file.name] = self._save_previews(raw_images, full_images)

        names = [p.name for p in lora_files]

        uid = str(unique_id)
        if total_loras <= min_count:
            print(f"[LoraPicker] {total_loras} loras <= min_count ({min_count}); culling finished, nothing trashed.")
            _pending.pop(uid, None)
            _finished[uid] = names
        else:
            payload = {
                "node_id": uid,
                "min_count": min_count,
                "captions": caption_lines,
                "loras": [{"name": name, "images": row_images[name]} for name in names],
            }
            _pending[uid] = {
                "folder": str(folder),
                "files": [str(p) for p in lora_files],
                "names": names,
                "min_count": min_count,
                "payload": payload,
            }
            _finished.pop(uid, None)
            print(f"[LoraPicker] Pick survivors ({total_loras} loras), then re-queue to continue the cull.")
            print(f"[LoraPicker] Pick on the node, or open {_picker_url()}.")

        grid = torch.cat([row_tensors[name] for name in names], dim=1)
        return (grid, "\n".join(names))
