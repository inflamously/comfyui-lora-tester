"""Node that fans one model/clip out into patched variants for a whole folder."""

import os

import folder_paths
import comfy.sd

from .common import SingleSlotLoraLoader


class LoraFolderDiffer(SingleSlotLoraLoader):

    @classmethod
    def INPUT_TYPES(s):
        # Unique folders among all registered lora files
        all_loras = folder_paths.get_filename_list("loras")

        folders = set()
        for lora in all_loras:
            dirname = os.path.dirname(lora)
            if dirname:
                # Normalize slashes just in case
                dirname = dirname.replace("\\", "/")
                folders.add(dirname)

        folder_list = sorted(folders)

        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "folder_path": (folder_list,),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "limit": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1, "tooltip": "Limit the number of LoRAs to load. 0 = no limit."}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "apply_folder_loras"
    CATEGORY = "lora_tester"

    def apply_folder_loras(self, model, clip, folder_path, strength, limit):
        all_loras = folder_paths.get_filename_list("loras")

        target_folder = folder_path.replace("\\", "/")

        filtered_loras = []
        for lora in all_loras:
            dirname = os.path.dirname(lora).replace("\\", "/")
            if dirname == target_folder:
                filtered_loras.append(lora)

        if limit > 0:
            filtered_loras = filtered_loras[:limit]

        models_out = []
        clips_out = []

        if not filtered_loras:
            print(f"LoraFolderDiffer: No LoRAs found in folder '{target_folder}'")
            return ([model], [clip])

        for lora_name in filtered_loras:
            lora = self.load_lora(lora_name)
            if lora is None:
                continue

            model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, lora, strength, strength)

            models_out.append(model_lora)
            clips_out.append(clip_lora)

        return (models_out, clips_out)
