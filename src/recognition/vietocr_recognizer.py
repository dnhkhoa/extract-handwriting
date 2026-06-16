from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.recognition.base_recognizer import LineRecognizer, RecognitionResult
from src.utils.image_utils import ImageArray, bgr_to_pil


class VietOCRRecognizer(LineRecognizer):
    """Adapter for VietOCR/VGG-Transformer style handwritten line recognizers."""

    def __init__(
        self,
        config_path: Path | None = None,
        weights_path: Path | None = None,
        model_name: str = "DungHugging/vietocr-handwritten-finetune",
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.predictor = None
        self._setup_error: str | None = None
        try:
            from vietocr.tool.config import Cfg  # type: ignore
            from vietocr.tool.predictor import Predictor  # type: ignore
        except ImportError:
            self._setup_error = (
                "VietOCR is not installed. Install with `pip install vietocr` and provide "
                "a compatible config/weights pair or implement Hugging Face loading for your model."
            )
            return

        if config_path is None or weights_path is None:
            self._setup_error = (
                "VietOCR requires local config_path and weights_path. For a Hugging Face model such as "
                "DungHugging/vietocr-handwritten-finetune, download the artifacts explicitly and pass "
                "their paths in configs/recognition.yaml or CLI integration."
            )
            return

        config = Cfg.load_config_from_file(str(config_path))
        config["weights"] = str(weights_path)
        if device != "auto":
            config["device"] = device
        self.predictor = Predictor(config)

    def recognize_line(self, image: ImageArray) -> RecognitionResult:
        if self.predictor is None:
            raise NotImplementedError(self._setup_error or "VietOCR predictor is not configured.")
        pil_image: Image.Image = bgr_to_pil(image) if image.ndim == 3 else Image.fromarray(image)
        text = self.predictor.predict(pil_image)
        return RecognitionResult(text=text, confidence=None, model_name=self.model_name)
