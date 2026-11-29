"""Create a real retinal-vessel overlay from an image and the configured checkpoint."""
from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app.config import Settings
from app.inference import RetinalPredictor
from app.inference.preprocessing import decode_rgb
from app.inference.visualization import blend_mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Fundus image to segment.")
    parser.add_argument("output", type=Path, help="PNG/JPEG path for the generated overlay.")
    parser.add_argument("--model-path", type=Path, help="Override MODEL_PATH from .env.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Override DEVICE from .env.")
    args = parser.parse_args()

    settings = Settings.from_environment()
    settings = replace(
        settings,
        model_path=args.model_path.expanduser() if args.model_path else settings.model_path,
        device=args.device or settings.device,
    )
    content = args.image.read_bytes()
    image = decode_rgb(content, settings.max_image_pixels)
    predictor = RetinalPredictor(settings)
    predictor.start()
    if not predictor.available:
        raise SystemExit(f"Could not load checkpoint: {predictor.load_error}")
    prediction = predictor.predict(content)
    encoded_mask = base64.b64decode(prediction.segmentation_mask)
    mask = cv2.imdecode(np.frombuffer(encoded_mask, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != image.shape[:2]:
        raise RuntimeError("The prediction mask could not be decoded at the source image dimensions.")
    overlay = blend_mask(image, mask > 127)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write overlay: {args.output}")
    print(f"Saved overlay to {args.output} ({prediction.processing_time_ms:.1f} ms).")


if __name__ == "__main__":
    main()
