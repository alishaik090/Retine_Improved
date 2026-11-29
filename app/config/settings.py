"""Runtime configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metrics_path: Path
    device: str
    log_level: str
    max_upload_bytes: int
    max_image_pixels: int
    api_key: str | None
    enable_test_time_augmentation: bool

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")

        def project_path(name: str, default: str) -> Path:
            path = Path(os.getenv(name, default)).expanduser()
            return path if path.is_absolute() else PROJECT_ROOT / path

        return cls(
            model_path=project_path("MODEL_PATH", "app/model/weights/vessel_unet_best.pt"),
            metrics_path=project_path("METRICS_PATH", "evaluation/segmentation_metrics.json"),
            device=os.getenv("DEVICE", "auto").lower(),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024,
            max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
            api_key=os.getenv("API_KEY") or None,
            enable_test_time_augmentation=os.getenv("ENABLE_TEST_TIME_AUGMENTATION", "false").lower() in {"1", "true", "yes"},
        )
