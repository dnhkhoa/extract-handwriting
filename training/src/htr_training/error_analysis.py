from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from htr_training.dataset import TrOCRLineDataset, write_jsonl
from htr_training.metrics import cer, compute_records_metrics, line_accuracy, wer
from htr_training.text_normalizer import normalize_text


def build_prediction_records(
    rows: list[dict[str, Any]],
    predictions: list[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row, pred in zip(rows, predictions):
        gt = normalize_text(row.get("text", ""))
        hyp = normalize_text(pred)
        records.append(
            {
                "image_path": row.get("image_path"),
                "ground_truth": gt,
                "prediction": hyp,
                "cer": cer(gt, hyp),
                "wer": wer(gt, hyp),
                "line_accuracy": line_accuracy(gt, hyp),
                "paper_type": row.get("paper_type", "unknown"),
                "writer_id": row.get("writer_id"),
            }
        )
    return records


def save_error_reports(records: list[dict[str, Any]], output_dir: Path, split_name: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_records_metrics(records)
    write_jsonl(output_dir / f"predictions_{split_name}.jsonl", records)
    df = pd.DataFrame(records).sort_values("cer", ascending=False)
    df.to_csv(output_dir / f"error_analysis_{split_name}.csv", index=False, encoding="utf-8-sig")
    (output_dir / f"metrics_{split_name}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def decode_trainer_predictions(processor: Any, prediction_output: Any) -> list[str]:
    predictions = prediction_output.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0
    token_ids = np.asarray(predictions)
    if token_ids.ndim == 3:
        token_ids = token_ids.argmax(axis=-1)
    token_ids = token_ids.astype(np.int64, copy=False)
    token_ids[token_ids < 0] = int(pad_token_id)
    return processor.batch_decode(token_ids, skip_special_tokens=True)


def predict_and_report(
    trainer: Any,
    processor: Any,
    dataset: TrOCRLineDataset,
    output_dir: Path,
    split_name: str,
) -> dict[str, Any]:
    output = trainer.predict(dataset)
    decoded = decode_trainer_predictions(processor, output)
    records = build_prediction_records(dataset.rows, decoded)
    return save_error_reports(records, output_dir, split_name)
