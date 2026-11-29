from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.inference.preprocessing import decode_rgb, field_of_view_mask


def png_bytes(width: int, height: int) -> bytes:
    image = Image.fromarray(np.full((height, width, 3), 127, dtype=np.uint8))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_decode_rejects_invalid_and_oversized_images() -> None:
    with pytest.raises(ValueError, match="readable"):
        decode_rgb(b"not-an-image", max_pixels=100)
    with pytest.raises(ValueError, match="pixel limit"):
        decode_rgb(png_bytes(11, 11), max_pixels=100)


def test_field_of_view_excludes_black_border() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[2:8, 2:8] = 100
    mask = field_of_view_mask(image)
    assert mask[5, 5]
    assert not mask[0, 0]
