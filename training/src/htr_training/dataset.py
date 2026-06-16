from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from torch.utils.data import Dataset
except ImportError:
    class Dataset:  # type: ignore[no-redef]
        """Minimal fallback so JSONL validation/splitting does not require torch."""

        pass

from htr_training.augmentations import SafeLineAugmenter
from htr_training.config import resolve_path
from htr_training.image_io import read_image_rgb, resize_line_preserve_aspect, validate_image
from htr_training.text_normalizer import normalize_text


@dataclass
class LineSample:
    image_path: Path
    text: str
    paper_type: str = "unknown"
    writer_id: str | None = None
    source: str = "custom"
    split: str | None = None
    width: int | None = None
    height: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "image_path": str(self.image_path),
            "text": self.text,
            "paper_type": self.paper_type,
            "writer_id": self.writer_id,
            "source": self.source,
            "split": self.split,
            "width": self.width,
            "height": self.height,
            "label_length": len(self.text),
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Annotation JSONL not found: {path}\n"
            "Create line-level annotations first. See training/data/README_DATA.md."
        )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_and_clean_samples(
    annotation_path: Path,
    normalize_unicode: bool = True,
    allowed_extensions: set[str] | None = None,
) -> tuple[list[LineSample], list[dict[str, Any]]]:
    rows = read_jsonl(annotation_path)
    if not rows:
        raise ValueError(
            f"No samples found in {annotation_path}. Add line-level image annotations before splitting."
        )
    allowed_extensions = allowed_extensions or {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    samples: list[LineSample] = []
    failures: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        raw_path = row.get("image_path")
        raw_text = row.get("text")
        if not raw_path:
            failures.append({"row": idx, "reason": "missing image_path", "sample": row})
            continue
        image_path = resolve_path(raw_path)
        text = normalize_text(str(raw_text or ""), normalize_unicode=normalize_unicode)
        if not text:
            failures.append({"row": idx, "image_path": str(image_path), "reason": "empty label"})
            continue
        if image_path.suffix.lower() not in allowed_extensions:
            failures.append({"row": idx, "image_path": str(image_path), "reason": "unsupported extension"})
            continue
        if not image_path.exists():
            failures.append({"row": idx, "image_path": str(image_path), "reason": "image not found"})
            continue
        try:
            width, height = validate_image(image_path)
        except Exception as exc:
            failures.append({"row": idx, "image_path": str(image_path), "reason": str(exc)})
            continue
        samples.append(
            LineSample(
                image_path=image_path,
                text=text,
                paper_type=str(row.get("paper_type") or "unknown"),
                writer_id=str(row["writer_id"]) if row.get("writer_id") else None,
                source=str(row.get("source") or "custom"),
                split=str(row["split"]).lower() if row.get("split") else None,
                width=width,
                height=height,
            )
        )
    if not samples:
        raise ValueError(
            "All dataset rows failed validation. Check failed_samples.jsonl for details after split_dataset runs."
        )
    return samples, failures


class TrOCRLineDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        processor: Any,
        image_height: int,
        max_image_width: int,
        max_target_length: int,
        augmenter: SafeLineAugmenter | None = None,
    ) -> None:
        self.rows = read_jsonl(jsonl_path)
        if not self.rows:
            raise ValueError(
                f"Prepared dataset is empty: {jsonl_path}\n"
                "Add cropped line images to training/data/custom/lines, add labels to "
                "training/data/custom/annotations/line_annotations.jsonl, then run:\n"
                "python -m htr_training.split_dataset --config training/configs/dataset.yaml"
            )
        self.processor = processor
        self.image_height = image_height
        self.max_image_width = max_image_width
        self.max_target_length = max_target_length
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image = read_image_rgb(resolve_path(row["image_path"]))
        if self.augmenter is not None:
            image = self.augmenter(image)
        image = resize_line_preserve_aspect(image, self.image_height, self.max_image_width)
        pixel_values = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values.squeeze(0)
        tokenized = self.processor.tokenizer(
            row["text"],
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        )
        labels = [
            token_id if token_id != self.processor.tokenizer.pad_token_id else -100
            for token_id in tokenized.input_ids
        ]
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "text": row["text"],
            "image_path": row["image_path"],
            "paper_type": row.get("paper_type", "unknown"),
            "writer_id": row.get("writer_id"),
        }
