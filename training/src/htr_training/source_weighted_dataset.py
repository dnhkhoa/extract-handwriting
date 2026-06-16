from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from htr_training.config import resolve_path
from htr_training.dataset import TrOCRLineDataset


def compute_sample_weight(
    row: dict[str, Any],
    source_weights: dict[str, float] | None = None,
    paper_type_weights: dict[str, float] | None = None,
) -> float:
    source_weights = source_weights or {}
    paper_type_weights = paper_type_weights or {}
    source = str(row.get("source") or "unknown")
    paper_type = str(row.get("paper_type") or "unknown")
    return max(0.0, float(source_weights.get(source, 1.0))) * max(
        0.0, float(paper_type_weights.get(paper_type, 1.0))
    )


def build_weighted_indices(
    rows: list[dict[str, Any]],
    source_weights: dict[str, float] | None,
    paper_type_weights: dict[str, float] | None,
    seed: int,
    target_size: int | None = None,
) -> list[int]:
    if not rows:
        return []
    weights = [compute_sample_weight(row, source_weights, paper_type_weights) for row in rows]
    if sum(weights) <= 0:
        raise ValueError("All sampling weights are zero; check source_weights/paper_type_weights.")
    target_size = target_size or len(rows)
    rng = random.Random(seed)
    return rng.choices(range(len(rows)), weights=weights, k=target_size)


def save_sampling_report(
    path: Path,
    rows: list[dict[str, Any]],
    indices: list[int],
    source_weights: dict[str, float] | None,
    paper_type_weights: dict[str, float] | None,
) -> None:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sampled_rows = [rows[i] for i in indices]
    report = {
        "num_original_rows": len(rows),
        "num_sampled_rows": len(indices),
        "source_weights": source_weights or {},
        "paper_type_weights": paper_type_weights or {},
        "original_source_distribution": dict(Counter(str(r.get("source") or "unknown") for r in rows)),
        "sampled_source_distribution": dict(Counter(str(r.get("source") or "unknown") for r in sampled_rows)),
        "original_paper_type_distribution": dict(Counter(str(r.get("paper_type") or "unknown") for r in rows)),
        "sampled_paper_type_distribution": dict(Counter(str(r.get("paper_type") or "unknown") for r in sampled_rows)),
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


class SourceWeightedTrOCRLineDataset(TrOCRLineDataset):
    def __init__(
        self,
        *args: Any,
        source_weights: dict[str, float] | None = None,
        paper_type_weights: dict[str, float] | None = None,
        seed: int = 42,
        target_size: int | None = None,
        report_path: Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.indices = build_weighted_indices(
            self.rows,
            source_weights=source_weights,
            paper_type_weights=paper_type_weights,
            seed=seed,
            target_size=target_size,
        )
        if report_path is not None:
            save_sampling_report(
                report_path,
                self.rows,
                self.indices,
                source_weights=source_weights,
                paper_type_weights=paper_type_weights,
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return super().__getitem__(self.indices[idx])
