"""Load a compatible checkpoint once at application startup."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import pickle

import torch

from .errors import ModelLoadError
from .model import build_segmenter


@dataclass(frozen=True)
class LoadedSegmentationModel:
    model: torch.nn.Module
    device: torch.device
    image_size: int
    architecture: str
    model_name: str
    threshold: float | None


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ModelLoadError("DEVICE=cuda was requested but CUDA is unavailable.")
    return torch.device(requested)


def load_segmentation_model(path: Path, device_name: str) -> LoadedSegmentationModel:
    if not path.is_file():
        raise ModelLoadError(f"Model checkpoint was not found: {path}")
    device = _resolve_device(device_name)
    try:
        # Checkpoints are data, not executable application code.  The service
        # accepts only tensor/primitive state dictionaries.
        checkpoint: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must be a dictionary.")
        architecture = str(checkpoint.get("architecture", "unet"))
        image_size = int(checkpoint["image_size"])
        if image_size <= 0:
            raise ValueError("Checkpoint image_size must be positive.")
        model_state = checkpoint["model_state"]
        if not isinstance(model_state, dict):
            raise ValueError("Checkpoint model_state must be a state dictionary.")
        model = build_segmenter(architecture, int(checkpoint.get("base_channels", 24))).to(device)
        model.load_state_dict(model_state)
        model.eval()
        threshold = checkpoint.get("threshold")
        if threshold is not None:
            threshold = float(threshold)
            if not 0 <= threshold <= 1:
                raise ValueError("Checkpoint threshold must be between 0 and 1.")
        return LoadedSegmentationModel(
            model=model,
            device=device,
            image_size=image_size,
            architecture=architecture,
            model_name=str(checkpoint.get("model", model.__class__.__name__)),
            threshold=threshold,
        )
    except (EOFError, OSError, pickle.UnpicklingError, KeyError, RuntimeError, ValueError, TypeError) as error:
        raise ModelLoadError(f"Unable to load model checkpoint: {error}") from error
