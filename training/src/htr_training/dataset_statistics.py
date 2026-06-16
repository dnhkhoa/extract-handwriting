from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any


def summarize_normalized_rows(rows: list[dict[str, Any]], failures: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    failures = failures or []
    label_lengths = [len(str(row.get("text", ""))) for row in rows]
    widths = [int(row["width"]) for row in rows if row.get("width") is not None]
    heights = [int(row["height"]) for row in rows if row.get("height") is not None]
    return {
        "valid_samples": len(rows),
        "failed_samples": len(failures),
        "split_counts": dict(Counter(str(row.get("split") or "unknown") for row in rows)),
        "paper_type_counts": dict(Counter(str(row.get("paper_type") or "unknown") for row in rows)),
        "writer_id_counts": dict(Counter(str(row.get("writer_id") or "unknown") for row in rows)),
        "granularity_counts": dict(Counter(str(row.get("granularity") or "unknown") for row in rows)),
        "label_length": _numeric_summary(label_lengths),
        "image_width": _numeric_summary(widths),
        "image_height": _numeric_summary(heights),
        "failure_reasons": dict(Counter(str(row.get("reason") or "unknown") for row in failures)),
    }


def _numeric_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {"min": min(values), "max": max(values), "mean": float(mean(values))}
