"""Singleton-ready prediction facade around the immutable trained model."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config.settings import Settings
from app.model.errors import ModelLoadError

from .postprocessing import mask_to_base64_png, threshold_mask
from .preprocessing import decode_rgb, field_of_view_mask, image_to_tensor


@dataclass(frozen=True)
class Prediction:
    mean_vessel_probability: float
    segmentation_mask: str
    processing_time_ms: float
    model_name: str
    threshold: float
    vessel_pixel_fraction: float
    image_width: int
    image_height: int


class RetinalPredictor:
    """Loads weights exactly once and preserves the original image preprocessing."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.loaded: "LoadedSegmentationModel | None" = None
        self.load_error: str | None = None
        self.threshold = 0.5

    def start(self) -> None:
        try:
            if not self.settings.model_path.is_file():
                raise ModelLoadError(f"Model checkpoint was not found: {self.settings.model_path}")
            # Importing PyTorch is deliberately deferred.  A missing-model health
            # probe must not need to load ML libraries, and main.py calls this
            # startup work in a worker thread.
            from app.model.load_model import load_segmentation_model

            self.loaded = load_segmentation_model(self.settings.model_path, self.settings.device)
            self.threshold = self.loaded.threshold if self.loaded.threshold is not None else _load_legacy_threshold(self.settings.metrics_path, self.threshold)
            if self.loaded.threshold is None:
                logging.getLogger(__name__).warning(
                    "checkpoint_threshold_missing using_legacy_metrics_threshold path=%s", self.settings.metrics_path
                )
            self.load_error = None
        except ModelLoadError as error:
            self.loaded = None
            self.load_error = str(error)

    @property
    def available(self) -> bool:
        return self.loaded is not None

    def predict(self, content: bytes) -> Prediction:
        if not self.loaded:
            raise ModelLoadError(self.load_error or "The model is unavailable.")
        import torch

        started = time.perf_counter()
        image = decode_rgb(content, self.settings.max_image_pixels)
        height, width = image.shape[:2]
        tensor = image_to_tensor(image, self.loaded.image_size, self.loaded.device)
        with torch.inference_mode():
            probability = torch.sigmoid(self.loaded.model(tensor))[0, 0]
            if self.settings.enable_test_time_augmentation:
                flipped = torch.flip(tensor, dims=[3])
                flipped_probability = torch.sigmoid(self.loaded.model(flipped))[0, 0]
                probability = (probability + torch.flip(flipped_probability, dims=[1])) / 2
        probability = probability.cpu().numpy()
        probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = threshold_mask(probability, self.threshold)
        fov = field_of_view_mask(image)
        valid_probability = probability[fov]
        valid_mask = mask[fov]
        elapsed_ms = (time.perf_counter() - started) * 1000
        return Prediction(
            mean_vessel_probability=float(valid_probability.mean()) if valid_probability.size else float(probability.mean()),
            segmentation_mask=mask_to_base64_png(mask),
            processing_time_ms=round(elapsed_ms, 3),
            model_name=self.loaded.model_name,
            threshold=self.threshold,
            vessel_pixel_fraction=float(valid_mask.mean()) if valid_mask.size else float(mask.mean()),
            image_width=width,
            image_height=height,
        )


def _load_legacy_threshold(metrics_path: Path, fallback: float) -> float:
    if not metrics_path.is_file():
        return fallback
    try:
        value = json.loads(metrics_path.read_text(encoding="utf-8")).get("threshold", fallback)
        return float(value) if value is not None else fallback
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return fallback
