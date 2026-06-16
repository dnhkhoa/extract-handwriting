from __future__ import annotations

from pathlib import Path

from src.recognition.base_recognizer import LineRecognizer, RecognitionResult
from src.utils.image_utils import ImageArray


class HTRVTRecognizer(LineRecognizer):
    """Research adapter placeholder for HTR-VT style recognizers."""

    def __init__(self, checkpoint_path: Path | None = None, model_name: str = "htr-vt") -> None:
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        raise NotImplementedError(
            "HTR-VT is included as a research adapter boundary only. Add the model code, "
            "tokenizer/alphabet, preprocessing, and checkpoint loading here before use."
        )

    def recognize_line(self, image: ImageArray) -> RecognitionResult:
        raise NotImplementedError("HTR-VT recognizer is not implemented yet.")
