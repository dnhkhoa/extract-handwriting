from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from htr_training.collator import TrOCRDataCollator
from htr_training.config import load_yaml, resolve_path
from htr_training.dataset import TrOCRLineDataset
from htr_training.error_analysis import predict_and_report
from htr_training.logging_utils import setup_logging
from htr_training.train_trocr import configure_model, load_processor, make_compute_metrics
from htr_training.train_trocr import _trainer_cls_kwargs

LOGGER = logging.getLogger(__name__)


def _import_eval_stack() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from transformers import (
            AutoProcessor,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            TrOCRProcessor,
            VisionEncoderDecoderModel,
        )
    except ImportError as exc:
        raise ImportError(
            "Evaluation requires transformers and torch. Install training requirements first."
        ) from exc
    return AutoProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor, VisionEncoderDecoderModel


def run(config_path: Path, checkpoint: Path) -> None:
    cfg = load_yaml(config_path)
    paths = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    report_dir = resolve_path(paths.get("report_dir", "training/reports/error_analysis"))
    setup_logging(report_dir / "evaluate.log")

    AutoProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrOCRProcessor, VisionEncoderDecoderModel = _import_eval_stack()
    checkpoint = resolve_path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    processor = load_processor(str(checkpoint), AutoProcessor, TrOCRProcessor)
    model = VisionEncoderDecoderModel.from_pretrained(str(checkpoint))

    image_height = int(model_cfg.get("image_height", 64))
    max_width = int(model_cfg.get("max_image_width", 1024))
    max_target_length = int(model_cfg.get("max_target_length", 192))
    configure_model(model, processor, max_length=max_target_length)
    test_jsonl = resolve_path(paths.get("test_jsonl", "training/data/prepared/test.jsonl"))
    val_jsonl = resolve_path(paths.get("val_jsonl", "training/data/prepared/val.jsonl"))

    args = Seq2SeqTrainingArguments(
        output_dir=str(report_dir / "eval_tmp"),
        per_device_eval_batch_size=int(train_cfg.get("eval_batch_size", 4)),
        predict_with_generate=True,
        generation_max_length=max_target_length,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        **_trainer_cls_kwargs(
            Seq2SeqTrainer,
            {
                "model": model,
                "args": args,
                "data_collator": TrOCRDataCollator(),
                "tokenizer": processor,
                "compute_metrics": make_compute_metrics(processor),
            },
        )
    )

    metrics: dict[str, Any] = {}
    if val_jsonl.exists():
        val_dataset = TrOCRLineDataset(val_jsonl, processor, image_height, max_width, max_target_length)
        metrics["val"] = predict_and_report(trainer, processor, val_dataset, report_dir, "val")
    if test_jsonl.exists():
        test_dataset = TrOCRLineDataset(test_jsonl, processor, image_height, max_width, max_target_length)
        metrics["test"] = predict_and_report(trainer, processor, test_dataset, report_dir, "test")
    if not metrics:
        raise FileNotFoundError("No val/test prepared JSONL files found for evaluation.")
    (report_dir / "metrics_checkpoint.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOGGER.info("Evaluation reports written to %s", report_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TrOCR checkpoint on val/test line datasets.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.checkpoint)


if __name__ == "__main__":
    main()
