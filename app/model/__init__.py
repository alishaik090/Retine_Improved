"""Lazy public model exports so health checks do not import PyTorch."""
from __future__ import annotations

from typing import Any

from .errors import ModelLoadError

__all__ = ["LoadedSegmentationModel", "ModelLoadError", "load_segmentation_model"]


def __getattr__(name: str) -> Any:
    if name in {"LoadedSegmentationModel", "load_segmentation_model"}:
        from .load_model import LoadedSegmentationModel, load_segmentation_model

        return {"LoadedSegmentationModel": LoadedSegmentationModel, "load_segmentation_model": load_segmentation_model}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
