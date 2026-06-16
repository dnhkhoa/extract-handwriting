from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm

from htr_training.config import PROJECT_ROOT, resolve_path
from htr_training.dataset import write_jsonl
from htr_training.dataset_statistics import summarize_normalized_rows
from htr_training.image_io import coerce_to_rgb_image, save_rgb_image
from htr_training.text_normalizer import normalize_text

LOGGER = logging.getLogger(__name__)

IMAGE_COLUMN_CANDIDATES = ["image", "img", "picture", "pixel_values", "line_image", "images"]
TEXT_COLUMN_CANDIDATES = ["text", "label", "transcription", "gt", "ground_truth", "answer"]
WRITER_COLUMN_CANDIDATES = ["writer_id", "writer", "author", "user_id"]
PAPER_TYPE_COLUMN_CANDIDATES = ["paper_type", "paper", "page_type"]
GRANULARITY_COLUMN_CANDIDATES = ["granularity", "level", "type"]


@dataclass(frozen=True)
class DatasetTarget:
    name: str
    role: str
    enabled: bool
    output_name: str


@dataclass(frozen=True)
class PreparedDatasetResult:
    dataset_name: str
    output_name: str
    rows: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    stats_path: Path
    failed_path: Path
    split_paths: dict[str, Path]


def load_hf_dataset(dataset_name: str) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face dataset preparation requires `datasets`. Install with:\n"
            "pip install -r training/requirements-training.txt"
        ) from exc

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        return load_dataset(dataset_name, token=token if token else None)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load Hugging Face dataset: {dataset_name}\n"
            "If this is a private or gated dataset, run:\n"
            "  hf auth login\n"
            "Then open the dataset page on Hugging Face and accept the terms if required.\n"
            f"Original error: {exc}"
        ) from exc


def print_dataset_overview(dataset_name: str, dataset: Any) -> dict[str, list[str]]:
    split_columns: dict[str, list[str]] = {}
    if _is_dataset_dict(dataset):
        print(f"Dataset: {dataset_name}")
        print(f"Splits: {list(dataset.keys())}")
        for split_name, split_ds in dataset.items():
            columns = list(getattr(split_ds, "column_names", []))
            split_columns[str(split_name)] = columns
            print(f"  {split_name}: {len(split_ds)} rows, columns={columns}")
    else:
        columns = list(getattr(dataset, "column_names", []))
        split_columns["train"] = columns
        print(f"Dataset: {dataset_name}")
        print(f"Splits: ['train']")
        print(f"  train: {len(dataset)} rows, columns={columns}")
    return split_columns


def infer_columns(columns: list[str], sample_row: dict[str, Any]) -> tuple[str, str]:
    image_col = _infer_column(columns, sample_row, IMAGE_COLUMN_CANDIDATES, _looks_like_image_value, "image")
    text_col = _infer_column(columns, sample_row, TEXT_COLUMN_CANDIDATES, _looks_like_text_value, "text")
    return image_col, text_col


def prepare_hf_dataset(
    target: DatasetTarget,
    output_cfg: dict[str, Any],
    processing_cfg: dict[str, Any],
    splitting_cfg: dict[str, Any],
    max_samples: int | None = None,
) -> PreparedDatasetResult:
    dataset = load_hf_dataset(target.name)
    print_dataset_overview(target.name, dataset)

    image_root = resolve_path(output_cfg["image_dir"]) / target.output_name
    normalized_dir = resolve_path(output_cfg["normalized_jsonl_dir"])
    metadata_dir = resolve_path(output_cfg["metadata_dir"])
    failed_dir = resolve_path(output_cfg["failed_dir"])
    image_format = str(processing_cfg.get("image_format", "jpg")).lower().lstrip(".")
    configured_max = processing_cfg.get("max_samples")
    effective_max = max_samples if max_samples is not None else configured_max
    effective_max = int(effective_max) if effective_max is not None else None

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    sample_index = 0
    inferred_columns: dict[str, dict[str, str]] = {}

    for original_split, split_ds in _iter_splits(dataset):
        if len(split_ds) == 0:
            continue
        first_row = _sample_row_for_inference(split_ds)
        columns = list(getattr(split_ds, "column_names", list(first_row.keys())))
        try:
            image_col, text_col = infer_columns(columns, first_row)
        except ValueError as exc:
            available = ", ".join(columns)
            raise ValueError(
                f"Could not infer image/text columns for {target.name} split '{original_split}'.\n"
                f"Available columns: {available}\n"
                "Pass a known dataset or extend IMAGE_COLUMN_CANDIDATES/TEXT_COLUMN_CANDIDATES in "
                "htr_training.hf_dataset_loader."
            ) from exc
        inferred_columns[original_split] = {"image_column": image_col, "text_column": text_col}

        iterator = tqdm(split_ds, desc=f"{target.output_name}:{original_split}", unit="sample")
        for row_index, row in enumerate(iterator):
            if effective_max is not None and len(rows) >= effective_max:
                break
            row = dict(row)
            try:
                item = _normalize_row(
                    row=row,
                    row_index=row_index,
                    sample_index=sample_index,
                    original_split=original_split,
                    image_col=image_col,
                    text_col=text_col,
                    image_root=image_root,
                    image_format=image_format,
                    source=target.name,
                    normalize_unicode=bool(processing_cfg.get("normalize_unicode", True)),
                )
                rows.append(item)
                sample_index += 1
            except Exception as exc:
                failure = {
                    "source": target.name,
                    "output_name": target.output_name,
                    "original_split": original_split,
                    "row_index": row_index,
                    "reason": str(exc),
                }
                failures.append(failure)
                if not bool(processing_cfg.get("skip_corrupted_images", True)):
                    raise
        if effective_max is not None and len(rows) >= effective_max:
            break

    if not rows:
        _write_failed(failed_dir / f"{target.output_name}_failed.jsonl", failures)
        raise ValueError(
            f"Zero valid samples remain after preparing {target.name}. "
            f"Failures were written to {failed_dir / f'{target.output_name}_failed.jsonl'}"
        )
    if failures and len(failures) >= len(rows):
        LOGGER.warning("Large number of failed samples for %s: %d failures, %d valid", target.name, len(failures), len(rows))

    split_rows = split_rows_train_val_test(
        rows,
        train_ratio=float(splitting_cfg.get("train_ratio", 0.8)),
        val_ratio=float(splitting_cfg.get("val_ratio", 0.1)),
        test_ratio=float(splitting_cfg.get("test_ratio", 0.1)),
        seed=int(splitting_cfg.get("seed", 42)),
    )

    split_paths: dict[str, Path] = {}
    for split, split_data in split_rows.items():
        path = normalized_dir / f"{target.output_name}_{split}.jsonl"
        write_jsonl(path, [_public_jsonl_row(row) for row in split_data])
        split_paths[split] = path

    failed_path = failed_dir / f"{target.output_name}_failed.jsonl"
    if bool(processing_cfg.get("save_failed_samples", True)):
        _write_failed(failed_path, failures)

    stats = summarize_normalized_rows(rows, failures)
    stats["dataset_name"] = target.name
    stats["output_name"] = target.output_name
    stats["role"] = target.role
    stats["inferred_columns"] = inferred_columns
    stats["split_paths"] = {k: _display_path(v) for k, v in split_paths.items()}
    stats_path = metadata_dir / f"{target.output_name}_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreparedDatasetResult(
        dataset_name=target.name,
        output_name=target.output_name,
        rows=rows,
        failures=failures,
        stats_path=stats_path,
        failed_path=failed_path,
        split_paths=split_paths,
    )


def split_rows_train_val_test(
    rows: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")
    shuffled = [dict(row) for row in rows]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        n_train = min(max(1, n_train), n - 2)
        n_val = min(max(1, n_val), n - n_train - 1)
    elif n == 2:
        n_train, n_val = 1, 1
    else:
        n_train, n_val = n, 0
    split_map = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    for split, split_rows in split_map.items():
        for row in split_rows:
            row["split"] = split
    return split_map


def _normalize_row(
    row: dict[str, Any],
    row_index: int,
    sample_index: int,
    original_split: str,
    image_col: str,
    text_col: str,
    image_root: Path,
    image_format: str,
    source: str,
    normalize_unicode: bool,
) -> dict[str, Any]:
    text = normalize_text(row.get(text_col, ""), normalize_unicode=normalize_unicode)
    if not text:
        raise ValueError("empty label")
    image = coerce_to_rgb_image(row.get(image_col))
    if image.width <= 1 or image.height <= 1:
        raise ValueError(f"invalid image dimensions: {image.width}x{image.height}")
    ext = "jpg" if image_format in {"jpg", "jpeg"} else image_format
    image_path = image_root / f"sample_{sample_index + 1:06d}.{ext}"
    width, height = save_rgb_image(image, image_path, image_format=image_format)
    return {
        "image_path": _display_path(image_path),
        "text": text,
        "paper_type": _optional_string(row, PAPER_TYPE_COLUMN_CANDIDATES, default="unknown"),
        "writer_id": _optional_string(row, WRITER_COLUMN_CANDIDATES, default=None),
        "source": source,
        "split": "unknown",
        "granularity": _optional_string(row, GRANULARITY_COLUMN_CANDIDATES, default="unknown"),
        "width": width,
        "height": height,
        "label_length": len(text),
        "original_split": original_split,
        "original_row_index": row_index,
    }


def _infer_column(
    columns: list[str],
    sample_row: dict[str, Any],
    likely_names: list[str],
    validator: Any,
    purpose: str,
) -> str:
    lower_to_original = {col.lower(): col for col in columns}
    matches = [lower_to_original[name] for name in likely_names if name in lower_to_original]
    valid_matches = [col for col in matches if validator(sample_row.get(col))]
    if len(valid_matches) == 1:
        return valid_matches[0]
    if len(valid_matches) > 1:
        raise ValueError(f"Ambiguous {purpose} columns: {valid_matches}")

    heuristic_matches = [col for col in columns if validator(sample_row.get(col))]
    if len(heuristic_matches) == 1:
        return heuristic_matches[0]
    if len(heuristic_matches) > 1:
        raise ValueError(f"Ambiguous {purpose} columns: {heuristic_matches}")
    raise ValueError(f"No {purpose} column inferred")


def _sample_row_for_inference(split_ds: Any, max_scan: int = 25) -> dict[str, Any]:
    best_row: dict[str, Any] | None = None
    scan_count = min(len(split_ds), max_scan)
    for idx in range(scan_count):
        row = dict(split_ds[idx])
        best_row = best_row or row
        columns = list(getattr(split_ds, "column_names", list(row.keys())))
        has_image = any(_looks_like_image_value(row.get(col)) for col in columns)
        has_text = any(_looks_like_text_value(row.get(col)) for col in columns)
        if has_image and has_text:
            return row
    if best_row is None:
        raise ValueError("Cannot infer columns from an empty dataset split.")
    return best_row


def _looks_like_image_value(value: Any) -> bool:
    if value is None:
        return False
    if hasattr(value, "save"):
        return True
    if isinstance(value, (str, Path)):
        suffix = Path(value).suffix.lower()
        return suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    if isinstance(value, bytes):
        return True
    if isinstance(value, dict):
        return value.get("bytes") is not None or value.get("path") is not None
    if hasattr(value, "shape"):
        return True
    if isinstance(value, list):
        return bool(value)
    return False


def _looks_like_text_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(normalize_text(value))
    if isinstance(value, (int, float)):
        return False
    return False


def _optional_string(row: dict[str, Any], candidates: list[str], default: str | None) -> str | None:
    lower_to_original = {col.lower(): col for col in row.keys()}
    for candidate in candidates:
        col = lower_to_original.get(candidate)
        if col is None:
            continue
        value = row.get(col)
        if value is not None and str(value).strip():
            return str(value)
    return default


def _iter_splits(dataset: Any) -> Iterable[tuple[str, Any]]:
    if _is_dataset_dict(dataset):
        for split_name, split_ds in dataset.items():
            yield str(split_name), split_ds
    else:
        yield "train", dataset


def _is_dataset_dict(dataset: Any) -> bool:
    try:
        from datasets import DatasetDict

        return isinstance(dataset, DatasetDict)
    except Exception:
        return hasattr(dataset, "keys") and all(hasattr(value, "column_names") for value in dataset.values())


def _write_failed(path: Path, failures: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for failure in failures:
            f.write(json.dumps(failure, ensure_ascii=False) + "\n")


def _public_jsonl_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "image_path": row["image_path"],
        "text": row["text"],
        "paper_type": row.get("paper_type", "unknown"),
        "writer_id": row.get("writer_id"),
        "source": row["source"],
        "split": row["split"],
        "granularity": row.get("granularity", "unknown"),
    }


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(resolved)
