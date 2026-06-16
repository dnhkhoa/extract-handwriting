from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.utils.image_utils import ImageArray


@dataclass
class RecognitionResult:
    text: str
    confidence: float | None
    model_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "model_name": self.model_name,
            "metadata": self.metadata,
        }


class LineRecognizer(ABC):
    model_name: str

    @abstractmethod
    def recognize_line(self, image: ImageArray) -> RecognitionResult:
        raise NotImplementedError


class DummyRecognizer(LineRecognizer):
    """Structure-test recognizer. It does not perform OCR and never pretends to."""

    def __init__(self, model_name: str = "dummy-structure-test") -> None:
        self.model_name = model_name

    def recognize_line(self, image: ImageArray) -> RecognitionResult:
        h, w = image.shape[:2]
        return RecognitionResult(
            text="",
            confidence=None,
            model_name=self.model_name,
            metadata={"note": "Dummy recognizer produced empty text.", "width": w, "height": h},
        )
