from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.io.file_validator import FileValidator
from src.io.pdf_loader import pdf_to_images
from src.preprocess.document_normalizer import DocumentNormalizer
from src.preprocess.paper_cleaner import PaperCleaner
from src.recognition.base_recognizer import DummyRecognizer, LineRecognizer
from src.recognition.trocr_recognizer import TrOCRRecognizer
from src.recognition.vietocr_recognizer import VietOCRRecognizer
from src.reconstruct.document_reconstructor import DocumentReconstructor
from src.segmentation.cropper import crop_line, save_line_crops
from src.segmentation.line_detector import OpenCVLineDetector
from src.utils.image_utils import ImageArray, imread, imwrite
from src.utils.jsonl import write_jsonl

LOGGER = logging.getLogger(__name__)


@dataclass
class PageOCRResult:
    page_id: str
    text: str
    lines: list[dict[str, Any]]
    paper_type: str
    normalized_image_path: Path
    line_boxes_image_path: Path


@dataclass
class OCRRunResult:
    output_dir: Path
    original_copy_path: Path
    pages: list[PageOCRResult]
    text_path: Path
    json_path: Path
    predictions_jsonl_path: Path


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
    return data


def create_recognizer(name: str = "dummy", config: dict[str, Any] | None = None) -> LineRecognizer:
    config = config or {}
    name = name.lower()
    if name == "dummy":
        return DummyRecognizer(model_name=config.get("model_name", "dummy-structure-test"))
    if name == "vietocr":
        return VietOCRRecognizer(
            config_path=Path(config["config_path"]) if config.get("config_path") else None,
            weights_path=Path(config["weights_path"]) if config.get("weights_path") else None,
            model_name=config.get("hf_model_id", "DungHugging/vietocr-handwritten-finetune"),
            device=config.get("device", "auto"),
        )
    if name == "trocr":
        return TrOCRRecognizer(
            model_id=config.get("hf_model_id", "microsoft/trocr-base-handwritten"),
            device=config.get("device", "auto"),
            local_files_only=bool(config.get("local_files_only", False)),
        )
    if name == "htr_vt":
        from src.recognition.htr_vt_recognizer import HTRVTRecognizer

        return HTRVTRecognizer(
            checkpoint_path=Path(config["checkpoint_path"]) if config.get("checkpoint_path") else None
        )
    raise ValueError(f"Unknown recognizer '{name}'. Choose one of: dummy, vietocr, trocr, htr_vt")


def load_input_pages(input_path: Path, dpi: int = 220) -> list[ImageArray]:
    if input_path.suffix.lower() == ".pdf":
        return pdf_to_images(input_path, dpi=dpi)
    return [imread(input_path)]


def process_document(
    input_path: Path,
    output_dir: Path,
    paper_type: str = "auto",
    config: dict[str, Any] | None = None,
    recognizer: LineRecognizer | None = None,
) -> OCRRunResult:
    config = config or {}
    input_config = config.get("input", {})
    preprocess_config = config.get("preprocess", {})
    segmentation_config = config.get("segmentation", {})
    recognition_config = config.get("recognition", {})
    reconstruction_config = config.get("reconstruction", {})

    validator = FileValidator(
        allowed_extensions=set(input_config.get("allowed_extensions", [])) or None,
        max_file_mb=int(input_config.get("max_file_mb", 100)),
    )
    validated = validator.validate(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_dir = output_dir / "original"
    original_copy = FileValidator.save_original_copy(validated.path, original_dir)

    pages = load_input_pages(validated.path, dpi=int(input_config.get("pdf_dpi", 220)))
    normalizer = DocumentNormalizer(
        max_long_side=int(preprocess_config.get("max_long_side", 2200)),
        enable_perspective=bool(preprocess_config.get("perspective_correction", True)),
        enable_deskew=bool(preprocess_config.get("deskew", True)),
    )
    cleaner = PaperCleaner(remove_lines=bool(preprocess_config.get("remove_paper_lines", True)))
    detector = OpenCVLineDetector(
        min_line_height=int(segmentation_config.get("min_line_height", 14)),
        min_line_width_ratio=float(segmentation_config.get("min_line_width_ratio", 0.05)),
        merge_vertical_gap=int(segmentation_config.get("merge_vertical_gap", 12)),
    )
    recognizer = recognizer or create_recognizer(
        str(recognition_config.get("recognizer", "dummy")),
        recognition_config,
    )
    reconstructor = DocumentReconstructor(
        paragraph_gap_ratio=float(reconstruction_config.get("paragraph_gap_ratio", 1.7))
    )

    all_page_results: list[PageOCRResult] = []
    all_prediction_rows: list[dict[str, Any]] = []
    page_texts: list[str] = []
    page_jsons: list[dict[str, Any]] = []

    for page_index, page_image in enumerate(pages, start=1):
        page_id = f"page_{page_index:04d}"
        LOGGER.info("Processing %s", page_id)
        page_debug_dir = output_dir / "debug" / page_id
        crop_dir = output_dir / "line_crops" / page_id

        normalization = normalizer.normalize(page_image, debug_dir=page_debug_dir)
        normalized_path = page_debug_dir / "normalization_05_deskewed.png"

        paper = cleaner.clean(normalization.normalized_gray, paper_type=paper_type, debug_dir=page_debug_dir)
        detection = detector.detect(paper.cleaned, debug_dir=page_debug_dir)
        boxes = detection.boxes
        crop_paths = save_line_crops(
            paper.cleaned,
            boxes,
            crop_dir,
            page_id=page_id,
            padding=int(segmentation_config.get("crop_padding", 8)),
        )

        recognitions = []
        for box in boxes:
            line_image = crop_line(paper.cleaned, box, padding=int(segmentation_config.get("crop_padding", 8)))
            recognitions.append(recognizer.recognize_line(line_image))

        reconstructed = reconstructor.reconstruct(boxes, recognitions)
        for line_record, crop_path in zip(reconstructed.lines, crop_paths):
            line_record["crop_path"] = str(crop_path)
            line_record["page_id"] = page_id
            line_record["paper_type"] = paper.paper_type
            all_prediction_rows.append(line_record)

        line_boxes_path = page_debug_dir / "lines_02_boxes.png"
        page_result = PageOCRResult(
            page_id=page_id,
            text=reconstructed.text,
            lines=reconstructed.lines,
            paper_type=paper.paper_type,
            normalized_image_path=normalized_path,
            line_boxes_image_path=line_boxes_path,
        )
        all_page_results.append(page_result)
        page_texts.append(reconstructed.text)
        page_jsons.append(
            {
                "page_id": page_id,
                "paper_type": paper.paper_type,
                "normalization": {
                    "resize_scale": normalization.resize_scale,
                    "skew_angle": normalization.skew_angle,
                    "page_boundary_found": normalization.page_boundary_found,
                },
                "text": reconstructed.text,
                "lines": reconstructed.lines,
                "debug": {
                    "normalized_image_path": str(normalized_path),
                    "line_boxes_image_path": str(line_boxes_path),
                },
            }
        )

    text_path = output_dir / "predictions" / "document.txt"
    json_path = output_dir / "predictions" / "document.json"
    predictions_jsonl_path = output_dir / "predictions" / "predictions.jsonl"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text("\n\n".join(page_texts), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {"input_path": str(validated.path), "original_copy_path": str(original_copy), "pages": page_jsons},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_jsonl(predictions_jsonl_path, all_prediction_rows)

    if config:
        config_copy = output_dir / "config_used.yaml"
        config_copy.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    return OCRRunResult(
        output_dir=output_dir,
        original_copy_path=original_copy,
        pages=all_page_results,
        text_path=text_path,
        json_path=json_path,
        predictions_jsonl_path=predictions_jsonl_path,
    )
