from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from htr_training.config import load_yaml, resolve_path, save_yaml
from htr_training.dataset import LineSample, validate_and_clean_samples, write_jsonl
from htr_training.logging_utils import setup_logging

LOGGER = logging.getLogger(__name__)


def _split_keys(keys: list[str], ratios: tuple[float, float, float], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = list(keys)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    if n >= 3:
        n_train = min(max(1, n_train), n - 2)
        n_val = min(max(1, n_val), n - n_train - 1)
    else:
        n_train = max(1, n - 1)
        n_val = 0
    split_map: dict[str, str] = {}
    for key in shuffled[:n_train]:
        split_map[key] = "train"
    for key in shuffled[n_train : n_train + n_val]:
        split_map[key] = "val"
    for key in shuffled[n_train + n_val :]:
        split_map[key] = "test"
    return split_map


def split_samples(
    samples: list[LineSample],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    split_by_writer: bool,
) -> dict[str, list[LineSample]]:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    fixed: dict[str, list[LineSample]] = {"train": [], "val": [], "test": []}
    remaining: list[LineSample] = []
    for sample in samples:
        if sample.split in fixed:
            fixed[sample.split].append(sample)
        else:
            remaining.append(sample)

    result = {k: list(v) for k, v in fixed.items()}
    if not remaining:
        return result

    if split_by_writer and all(s.writer_id for s in remaining):
        writer_ids = sorted({str(s.writer_id) for s in remaining})
        writer_split = _split_keys(writer_ids, (train_ratio, val_ratio, test_ratio), seed)
        for sample in remaining:
            result[writer_split[str(sample.writer_id)]].append(sample)
    else:
        sample_keys = [str(i) for i in range(len(remaining))]
        sample_split = _split_keys(sample_keys, (train_ratio, val_ratio, test_ratio), seed)
        for i, sample in enumerate(remaining):
            result[sample_split[str(i)]].append(sample)
    return result


def dataset_statistics(splits: dict[str, list[LineSample]]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for split, samples in splits.items():
        labels = [len(s.text) for s in samples]
        widths = [int(s.width or 0) for s in samples]
        heights = [int(s.height or 0) for s in samples]
        stats[split] = {
            "count": len(samples),
            "paper_type": dict(Counter(s.paper_type for s in samples)),
            "writer_id": dict(Counter(s.writer_id or "unknown" for s in samples)),
            "label_length": {
                "min": min(labels) if labels else None,
                "max": max(labels) if labels else None,
                "mean": mean(labels) if labels else None,
            },
            "image_size": {
                "width_min": min(widths) if widths else None,
                "width_max": max(widths) if widths else None,
                "width_mean": mean(widths) if widths else None,
                "height_min": min(heights) if heights else None,
                "height_max": max(heights) if heights else None,
                "height_mean": mean(heights) if heights else None,
            },
        }
    stats["total"] = sum(len(v) for v in splits.values())
    return stats


def _write_failures(path: Path, failures: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in failures:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    paths = cfg.get("paths", {})
    split_cfg = cfg.get("split", {})
    data_cfg = cfg.get("data", {})
    report_dir = resolve_path(paths.get("report_dir", "training/experiments/dataset_preparation"))
    setup_logging(report_dir / "split_dataset.log")

    annotations = resolve_path(paths.get("annotations_jsonl", "training/data/custom/annotations/line_annotations.jsonl"))
    allowed = {e.lower() for e in data_cfg.get("allowed_image_extensions", [])} or None
    samples, failures = validate_and_clean_samples(
        annotations,
        normalize_unicode=bool(data_cfg.get("normalize_unicode", True)),
        allowed_extensions=allowed,
    )
    LOGGER.info("Validated %d samples, rejected %d samples", len(samples), len(failures))

    splits = split_samples(
        samples,
        float(split_cfg.get("train", 0.8)),
        float(split_cfg.get("val", 0.1)),
        float(split_cfg.get("test", 0.1)),
        int(split_cfg.get("seed", 42)),
        bool(split_cfg.get("split_by_writer", True)),
    )
    if not splits["train"]:
        raise ValueError("Train split is empty. Add more data or adjust split ratios.")
    if not splits["val"]:
        LOGGER.warning("Validation split is empty. Early stopping and best-checkpoint selection need validation data.")

    output_dir = resolve_path(paths.get("output_dir", "training/data/prepared"))
    for split, rows in splits.items():
        for row in rows:
            row.split = split
        write_jsonl(output_dir / f"{split}.jsonl", [s.to_json() for s in rows])

    stats = dataset_statistics(splits)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "dataset_statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_failures(report_dir / "failed_samples.jsonl", failures)
    write_jsonl(report_dir / "cleaned_dataset.jsonl", [s.to_json() for s in samples])
    save_yaml(report_dir / "dataset_config_snapshot.yaml", cfg)
    LOGGER.info("Wrote prepared splits to %s", output_dir)
    LOGGER.info("Wrote dataset report to %s", report_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and split Vietnamese handwritten line dataset.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
