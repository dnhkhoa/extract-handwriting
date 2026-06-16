from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from htr_training.config import resolve_path
from htr_training.image_io import read_image_rgb
from htr_training.text_normalizer import normalize_text


DEFAULT_OCR_INSTRUCTION = (
    "Recognize the complete Vietnamese handwritten text in this line image. "
    "Return only the transcription, preserve Vietnamese diacritics, and do not explain."
)


def read_jsonl_no_torch(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Annotation JSONL not found: {path}")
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


class UnslothVisionOCRDataset:
    """Line-level OCR dataset formatted as a vision chat conversation.

    Each item follows Unsloth's VLM convention:
    user: instruction + image
    assistant: target transcription
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        instruction: str = DEFAULT_OCR_INSTRUCTION,
        max_samples: int | None = None,
    ) -> None:
        self.jsonl_path = resolve_path(jsonl_path)
        self.instruction = instruction
        rows = read_jsonl_no_torch(self.jsonl_path)
        if max_samples is not None:
            rows = rows[: int(max_samples)]
        self.rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, start=1):
            text = normalize_text(str(row.get("text") or ""))
            if not text:
                continue
            image_path = resolve_path(row.get("image_path", ""))
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image for Unsloth VLM dataset at row {idx}: {image_path}")
            item = dict(row)
            item["text"] = text
            item["image_path"] = str(image_path)
            self.rows.append(item)
        if not self.rows:
            raise ValueError(f"No valid OCR rows found for Unsloth VLM dataset: {self.jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image = read_image_rgb(resolve_path(row["image_path"]))
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.instruction},
                        {"type": "image", "image": image},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": row["text"]},
                    ],
                },
            ],
            "image_path": row["image_path"],
            "text": row["text"],
            "paper_type": row.get("paper_type", "unknown"),
            "writer_id": row.get("writer_id"),
            "source": row.get("source", "unknown"),
        }
