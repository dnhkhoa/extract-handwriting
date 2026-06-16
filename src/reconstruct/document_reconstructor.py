from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.postprocess.vietnamese_text import normalize_vietnamese_text
from src.recognition.base_recognizer import RecognitionResult
from src.segmentation.line_sorter import LineBox


@dataclass
class ReconstructedDocument:
    text: str
    lines: list[dict[str, Any]]
    paragraphs: list[str]


class DocumentReconstructor:
    def __init__(self, paragraph_gap_ratio: float = 1.7, preserve_line_breaks: bool = True) -> None:
        self.paragraph_gap_ratio = paragraph_gap_ratio
        self.preserve_line_breaks = preserve_line_breaks

    def reconstruct(
        self,
        boxes: list[LineBox],
        recognitions: list[RecognitionResult],
    ) -> ReconstructedDocument:
        if len(boxes) != len(recognitions):
            raise ValueError("boxes and recognitions must have the same length")

        records = []
        for idx, (box, rec) in enumerate(zip(boxes, recognitions), start=1):
            line_id = box.line_id or f"line_{idx:04d}"
            records.append(
                {
                    "line_id": line_id,
                    "bbox": [box.x, box.y, box.w, box.h],
                    "text": normalize_vietnamese_text(rec.text),
                    "confidence": rec.confidence,
                    "model_name": rec.model_name,
                    "metadata": rec.metadata,
                }
            )

        paragraphs = self._merge_paragraphs(boxes, [r["text"] for r in records])
        separator = "\n" if self.preserve_line_breaks else " "
        text = "\n\n".join(separator.join(p) for p in paragraphs)
        return ReconstructedDocument(
            text=normalize_vietnamese_text(text),
            lines=records,
            paragraphs=[separator.join(p) for p in paragraphs],
        )

    def _merge_paragraphs(self, boxes: list[LineBox], texts: list[str]) -> list[list[str]]:
        if not texts:
            return []
        if len(texts) == 1:
            return [[texts[0]]]

        heights = [b.h for b in boxes if b.h > 0]
        median_height = sorted(heights)[len(heights) // 2] if heights else 20
        paragraphs: list[list[str]] = [[texts[0]]]
        previous = boxes[0]
        for box, text in zip(boxes[1:], texts[1:]):
            gap = box.y - previous.bottom
            if gap > median_height * self.paragraph_gap_ratio:
                paragraphs.append([text])
            else:
                paragraphs[-1].append(text)
            previous = box
        return paragraphs
