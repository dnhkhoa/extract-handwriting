from __future__ import annotations

from pathlib import Path

from src.segmentation.line_sorter import LineBox
from src.utils.image_utils import ImageArray, clip_box, imwrite


def crop_line(image: ImageArray, box: LineBox, padding: int = 8) -> ImageArray:
    h, w = image.shape[:2]
    x, y, bw, bh = clip_box(box.bbox, w, h, padding=padding)
    return image[y : y + bh, x : x + bw].copy()


def save_line_crops(
    image: ImageArray,
    boxes: list[LineBox],
    output_dir: Path,
    page_id: str,
    padding: int = 8,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, box in enumerate(boxes, start=1):
        crop = crop_line(image, box, padding=padding)
        line_id = box.line_id or f"line_{idx:04d}"
        path = output_dir / f"{page_id}_{line_id}.png"
        imwrite(path, crop)
        paths.append(path)
    return paths
