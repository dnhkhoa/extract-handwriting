from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.cer import cer
from src.evaluation.wer import wer
from src.postprocess.vietnamese_text import normalize_vietnamese_text
from src.utils.jsonl import read_jsonl


def _key(row: dict[str, Any]) -> str:
    return str(row.get("line_id") or row.get("id") or row.get("image") or row.get("image_path"))


def evaluate_jsonl(pred_path: Path, gt_path: Path, output_dir: Path | None = None) -> dict[str, Any]:
    pred_rows = read_jsonl(pred_path)
    gt_rows = read_jsonl(gt_path)
    pred_by_key = {_key(row): row for row in pred_rows}

    records: list[dict[str, Any]] = []
    for gt in gt_rows:
        key = _key(gt)
        pred = pred_by_key.get(key, {})
        reference = str(gt.get("text", ""))
        hypothesis = str(pred.get("text", ""))
        records.append(
            {
                "line_id": key,
                "paper_type": gt.get("paper_type", pred.get("paper_type", "unknown")),
                "reference": reference,
                "hypothesis": hypothesis,
                "cer": cer(reference, hypothesis),
                "wer": wer(reference, hypothesis),
                "line_correct": normalize_vietnamese_text(reference)
                == normalize_vietnamese_text(hypothesis),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        summary = {"num_lines": 0, "cer": None, "wer": None, "line_accuracy": None}
    else:
        summary = {
            "num_lines": int(len(df)),
            "cer": float(df["cer"].mean()),
            "wer": float(df["wer"].mean()),
            "line_accuracy": float(df["line_correct"].mean()),
            "by_paper_type": df.groupby("paper_type")[["cer", "wer", "line_correct"]]
            .mean()
            .rename(columns={"line_correct": "line_accuracy"})
            .reset_index()
            .to_dict(orient="records"),
        }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "evaluation_lines.csv", index=False, encoding="utf-8-sig")
        (output_dir / "evaluation_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary
