"""Pick the fastest hardware PyTorch can use on this machine."""
from __future__ import annotations

import torch

import config


def pick_device(preference: str | None = None) -> str:
    pref = (preference or config.DEVICE or "auto").lower()
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def yolo_device(device: str) -> str:
    """Ultralytics wants a GPU index ("0") instead of "cuda"."""
    if device == "cuda":
        return "0"
    if device.startswith("cuda:"):
        return device.split(":", 1)[1]
    return device
