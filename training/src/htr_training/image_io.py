from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def read_image_rgb(path: Path) -> Image.Image:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable or corrupted image: {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def validate_image(path: Path) -> tuple[int, int]:
    image = read_image_rgb(path)
    width, height = image.size
    if width <= 1 or height <= 1:
        raise ValueError(f"Image has invalid dimensions {width}x{height}: {path}")
    return width, height


def resize_line_preserve_aspect(image: Image.Image, image_height: int = 64, max_width: int = 1024) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    scale = image_height / float(height)
    new_width = max(1, min(max_width, int(round(width * scale))))
    resample = Image.Resampling.BICUBIC
    resized = image.resize((new_width, image_height), resample=resample)
    canvas = Image.new("RGB", (max_width, image_height), (255, 255, 255))
    canvas.paste(resized, (0, 0))
    return canvas


def coerce_to_rgb_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (str, Path)):
        return read_image_rgb(Path(value))
    if isinstance(value, bytes):
        import io

        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            import io

            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path") is not None:
            return read_image_rgb(Path(value["path"]))
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "detach") and hasattr(value, "cpu"):
        arr = value.detach().cpu().numpy()
    elif isinstance(value, list):
        arr = np.asarray(value)
    else:
        raise TypeError(f"Unsupported image value type: {type(value).__name__}")

    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    if arr.ndim == 3:
        if arr.shape[0] in {1, 3, 4} and arr.shape[-1] not in {1, 3, 4}:
            arr = np.transpose(arr, (1, 2, 0))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image array shape: {arr.shape}")


def save_rgb_image(image: Image.Image, path: Path, image_format: str = "jpg") -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = image.convert("RGB")
    if image_format.lower() in {"jpg", "jpeg"}:
        image.save(path, format="JPEG", quality=95, optimize=True)
    elif image_format.lower() == "png":
        image.save(path, format="PNG")
    else:
        image.save(path)
    width, height = validate_image(path)
    return width, height
