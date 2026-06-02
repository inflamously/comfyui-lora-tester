from .lora_check import LoraFolderStepper


class LoraStrengthStepper(LoraFolderStepper):
    """
    Backward-compatible alias for the folder-based stepper node.
    This keeps the existing import/node key while exposing the
    folder_path/cfg/steps/sampler/scheduler/seed workflow plus weights.
    """

    pass
