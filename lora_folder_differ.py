import folder_paths
import comfy.utils
import comfy.sd
import os

class LoraFolderDiffer:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(s):
        # Get all lora filenames
        all_loras = folder_paths.get_filename_list("loras")
        
        # Extract unique folders
        folders = set()
        for lora in all_loras:
            # Split path to get the folder part
            dirname = os.path.dirname(lora)
            if dirname:
                # Normalize slashes just in case
                dirname = dirname.replace("\\", "/")
                folders.add(dirname)
        
        # Sort and add "Root" or empty option
        folder_list = sorted(list(folders))
        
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

    def load_lora(self, lora_name):
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)

        if self.loaded_lora and self.loaded_lora[0] == lora_path:
            return self.loaded_lora[1]
        else:
            self.loaded_lora = None

        lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
        self.loaded_lora = (lora_path, lora)

        return lora

    def apply_folder_loras(self, model, clip, folder_path, strength, limit):
        all_loras = folder_paths.get_filename_list("loras")
        
        # Filter by folder path
        target_folder = folder_paths.replace("\\", "/")
        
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
