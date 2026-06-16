from __future__ import annotations

from typing import Any


SUPPORTED_DATASETS = {
    "viet_handwriting_ocr": "5CD-AI/Viet-Handwriting-OCR",
    "viet_handwriting_ocr_v2": "5CD-AI/Viet-Handwriting-OCR-v2",
}


def load_hf_dataset(name_or_id: str, split: str | None = None, streaming: bool = True, **kwargs: Any) -> Any:
    """Load supported Hugging Face datasets only when explicitly called."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Hugging Face dataset loading requires `pip install datasets`. "
            "Datasets are never downloaded automatically by the OCR pipeline."
        ) from exc

    dataset_id = SUPPORTED_DATASETS.get(name_or_id, name_or_id)
    if dataset_id not in SUPPORTED_DATASETS.values():
        allowed = ", ".join(SUPPORTED_DATASETS.values())
        raise ValueError(f"Unsupported dataset '{name_or_id}'. Supported datasets: {allowed}")
    return load_dataset(dataset_id, split=split, streaming=streaming, **kwargs)
