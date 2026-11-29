"""Input decoding and tensor conversion; matches the original inference path."""
from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def decode_rgb(content: bytes, max_pixels: int) -> np.ndarray:
    """Decode an image only after rejecting malformed or implausibly large inputs."""
    try:
        with Image.open(BytesIO(content)) as candidate:
            width, height = candidate.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError(f"The image exceeds the {max_pixels:,}-pixel limit.")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a readable image.") from error
    encoded = np.frombuffer(content, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The uploaded file is not a readable image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def image_to_tensor(image: np.ndarray, image_size: int, device: torch.device) -> torch.Tensor:
    import torch

    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(device) / 255.0


def field_of_view_mask(image: np.ndarray) -> np.ndarray:
    """Approximate the retinal field of view, excluding the black camera border."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    foreground = (gray > 10).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if count <= 1:
        return np.ones(gray.shape, dtype=bool)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label
