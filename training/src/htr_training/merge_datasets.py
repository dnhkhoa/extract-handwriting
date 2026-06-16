from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from htr_training.config import resolve_path
from htr_training.dataset import read_jsonl, write_jsonl
from htr_training.image_io import validate_image
from htr_training.text_normalizer import normalize_text


REQUIRED_FIELDS = ["image_path", "text", "source"]


def merge_jsonl_files(inputs: list[Path], output: Path, validate_paths: bool = True) -> dict[str, Any]:
    merged: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for input_path in inputs:
        input_path = resolve_path(input_path)
        rows = read_jsonl(input_path)
        for row_idx, row in enumerate(rows, start=1):
            try:
                merged.append(normalize_merged_row(row, validate_paths=validate_paths))
            except Exception as exc:
                failures.append({"input": str(input_path), "row": row_idx, "reason": str(exc)})
    if not merged:
        raise ValueError(f"No valid rows remain after merging {len(inputs)} input files.")
    output = resolve_path(output)
    write_jsonl(output, merged)
    report = {
        "output": str(output),
        "input_files": [str(resolve_path(p)) for p in inputs],
        "valid_rows": len(merged),
        "failed_rows": len(failures),
        "source_distribution": dict(Counter(str(row.get("source") or "unknown") for row in merged)),
        "paper_type_distribution": dict(Counter(str(row.get("paper_type") or "unknown") for row in merged)),
        "granularity_distribution": dict(Counter(str(row.get("granularity") or "unknown") for row in merged)),
        "failures": failures[:200],
    }
    output.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def normalize_merged_row(row: dict[str, Any], validate_paths: bool) -> dict[str, Any]:
    for field in REQUIRED_FIELDS:
        if not row.get(field):
            raise ValueError(f"missing required field: {field}")
    image_path = resolve_path(row["image_path"])
    if validate_paths:
        validate_image(image_path)
    text = normalize_text(row["text"])
    if not text:
        raise ValueError("empty text after normalization")
    return {
        "image_path": str(row["image_path"]),
        "text": text,
        "paper_type": str(row.get("paper_type") or "unknown"),
        "writer_id": row.get("writer_id"),
        "source": str(row.get("source") or "unknown"),
        "split": row.get("split"),
        "granularity": str(row.get("granularity") or "unknown"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multiple normalized OCR JSONL datasets.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--no-validate-paths", action="store_true")
    args = parser.parse_args()
    report = merge_jsonl_files(args.inputs, args.output, validate_paths=not args.no_validate_paths)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
