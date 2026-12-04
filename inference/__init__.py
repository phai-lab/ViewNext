"""Inference for the camera-conditioned novel-view-synthesis adapter on MiniMax-H3 FL2VA (image and video mode)."""

from .scene import Scene, View, load_scene

__all__ = ["NVSModel", "Scene", "View", "load_scene"]


def __getattr__(name):   # keep `import inference` light: torch/diffsynth load with the model
    if name == "NVSModel":
        from .model import NVSModel
        return NVSModel
    raise AttributeError(name)
