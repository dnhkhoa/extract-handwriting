from __future__ import annotations

from PIL import Image

from src.recognition.base_recognizer import LineRecognizer, RecognitionResult
from src.utils.image_utils import ImageArray, bgr_to_pil


class TrOCRRecognizer(LineRecognizer):
    """Optional Hugging Face TrOCR adapter."""

    def __init__(
        self,
        model_id: str = "microsoft/trocr-base-handwritten",
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_id
        try:
            import torch  # type: ignore
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore
        except ImportError as exc:
            raise NotImplementedError(
                "TrOCR requires optional dependencies: `pip install transformers torch`."
            ) from exc

        self.torch = torch
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_id, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()

    def recognize_line(self, image: ImageArray) -> RecognitionResult:
        pil_image: Image.Image = (
            bgr_to_pil(image) if image.ndim == 3 else Image.fromarray(image).convert("RGB")
        )
        with self.torch.inference_mode():
            pixel_values = self.processor(images=pil_image, return_tensors="pt").pixel_values.to(self.device)
            generated_ids = self.model.generate(pixel_values)
        text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return RecognitionResult(text=text, confidence=None, model_name=self.model_name)
