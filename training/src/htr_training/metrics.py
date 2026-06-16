from __future__ import annotations

from collections import defaultdict
from typing import Any

import jiwer

from htr_training.text_normalizer import normalize_text


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            old = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = old
    return dp[n]


def cer(reference: str, prediction: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(prediction)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(list(ref), list(hyp)) / len(ref)


def wer(reference: str, prediction: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(prediction)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def line_accuracy(reference: str, prediction: str) -> float:
    return float(normalize_text(reference) == normalize_text(prediction))


def compute_records_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot compute metrics for an empty prediction set.")
    total_cer = sum(float(r["cer"]) for r in records) / len(records)
    total_wer = sum(float(r["wer"]) for r in records) / len(records)
    total_acc = sum(float(r["line_accuracy"]) for r in records) / len(records)
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_paper[str(row.get("paper_type") or "unknown")].append(row)
    breakdown = {}
    for paper_type in ["blank", "lined", "grid", "unknown"]:
        rows = by_paper.get(paper_type, [])
        if not rows:
            breakdown[paper_type] = {"count": 0, "cer": None, "wer": None, "line_accuracy": None}
            continue
        breakdown[paper_type] = {
            "count": len(rows),
            "cer": sum(float(r["cer"]) for r in rows) / len(rows),
            "wer": sum(float(r["wer"]) for r in rows) / len(rows),
            "line_accuracy": sum(float(r["line_accuracy"]) for r in rows) / len(rows),
        }
    return {
        "count": len(records),
        "cer": total_cer,
        "wer": total_wer,
        "line_accuracy": total_acc,
        "paper_type_breakdown": breakdown,
    }
