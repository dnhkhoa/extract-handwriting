from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps


ImageArray = np.ndarray
BBox = tuple[int, int, int, int]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def imread(path: Path, flags: int = cv2.IMREAD_COLOR) -> ImageArray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def imwrite(path: Path, image: ImageArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Could not encode image for writing: {path}")
    encoded.tofile(str(path))


def pil_to_bgr(image: Image.Image) -> ImageArray:
    rgb = np.array(ImageOps.exif_transpose(image.convert("RGB")))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(image: ImageArray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def to_gray(image: ImageArray) -> ImageArray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_long_side(image: ImageArray, max_long_side: int) -> tuple[ImageArray, float]:
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return image.copy(), 1.0
    scale = max_long_side / float(long_side)
    resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def draw_boxes(
    image: ImageArray,
    boxes: Iterable[BBox],
    color: tuple[int, int, int] = (0, 180, 0),
    thickness: int = 2,
) -> ImageArray:
    out = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(
            out,
            str(idx),
            (x, max(15, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def clip_box(box: BBox, width: int, height: int, padding: int = 0) -> BBox:
    x, y, w, h = box
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    return x1, y1, max(0, x2 - x1), max(0, y2 - y1)
