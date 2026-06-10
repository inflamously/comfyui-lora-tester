"""Node that fans one model/clip out into per-lora patched variants."""

import folder_paths
import comfy.sd

from .common import SingleSlotLoraLoader


class LoraDiffer(SingleSlotLoraLoader):

    @classmethod
    def INPUT_TYPES(s):
        loras = ["None"] + folder_paths.get_filename_list("loras")
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "lora_1": (loras,),
                "lora_2": (loras,),
                "lora_3": (loras,),
                "lora_4": (loras,),
                "lora_5": (loras,),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "apply_lora_diff"
    CATEGORY = "lora_tester"

    def apply_lora_diff(self, model, clip, strength, lora_1, lora_2, lora_3, lora_4, lora_5):
        lora_names = [lora_1, lora_2, lora_3, lora_4, lora_5]

        models_out = []
        clips_out = []

        for lora_name in lora_names:
            lora = self.load_lora(lora_name)
            if lora is None:
                continue

            model_lora, clip_lora = comfy.sd.load_lora_for_models(model, clip, lora, strength, strength)

            models_out.append(model_lora)
            clips_out.append(clip_lora)

        if not models_out:
            # If no loras selected, return original model as a single item list
            # Or should we error? Returning original seems safer.
            return ([model], [clip])

        return (models_out, clips_out)
