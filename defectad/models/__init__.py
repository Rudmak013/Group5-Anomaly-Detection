from .patchcore import PatchCore
from .padim import PaDiM
from .fastflow import FastFlow

METHODS = {"patchcore": PatchCore, "padim": PaDiM, "fastflow": FastFlow}


def build_detector(method, cfg, device):
    return METHODS[method](cfg, device)
