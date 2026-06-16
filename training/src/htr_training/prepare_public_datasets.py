from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from htr_training.config import load_yaml, resolve_path
from htr_training.hf_dataset_loader import DatasetTarget, prepare_hf_dataset
from htr_training.logging_utils import setup_logging

LOGGER = logging.getLogger(__name__)


def _targets_from_config(cfg: dict[str, Any]) -> list[DatasetTarget]:
    targets: list[DatasetTarget] = []
    for row in cfg.get("datasets", []):
        targets.append(
            DatasetTarget(
                name=str(row["name"]),
                role=str(row.get("role", "unknown")),
                enabled=bool(row.get("enabled", False)),
                output_name=str(row.get("output_name") or _safe_output_name(str(row["name"]))),
            )
        )
    if not targets:
        raise ValueError("No datasets configured in public_datasets.yaml")
    return targets


def _safe_output_name(name: str) -> str:
    return name.lower().replace("/", "_").replace("-", "_").replace(" ", "_")


def select_targets(cfg: dict[str, Any], dataset_name: str | None, all_enabled: bool) -> list[DatasetTarget]:
    targets = _targets_from_config(cfg)
    if dataset_name and all_enabled:
        raise ValueError("Use either --dataset or --all-enabled, not both.")
    if dataset_name:
        selected = [target for target in targets if target.name == dataset_name or target.output_name == dataset_name]
        if not selected:
            available = ", ".join(target.name for target in targets)
            raise ValueError(f"Dataset '{dataset_name}' is not in config. Available: {available}")
        return selected
    if all_enabled:
        selected = [target for target in targets if target.enabled]
        if not selected:
            raise ValueError("No enabled datasets found in config.")
        return selected
    raise ValueError("Specify --dataset <name> or --all-enabled.")


def ensure_output_dirs(output_cfg: dict[str, Any]) -> None:
    for key in ["root_dir", "image_dir", "normalized_jsonl_dir", "metadata_dir", "failed_dir"]:
        path = resolve_path(output_cfg[key])
        path.mkdir(parents=True, exist_ok=True)


def run(config_path: Path, dataset_name: str | None, all_enabled: bool, max_samples: int | None) -> None:
    cfg = load_yaml(config_path)
    output_cfg = cfg.get("output", {})
    processing_cfg = cfg.get("processing", {})
    splitting_cfg = cfg.get("splitting", {})
    ensure_output_dirs(output_cfg)
    log_path = resolve_path(output_cfg["metadata_dir"]) / "prepare_public_datasets.log"
    setup_logging(log_path)

    selected = select_targets(cfg, dataset_name, all_enabled)
    LOGGER.info("Preparing %d public dataset(s)", len(selected))
    results = []
    for target in selected:
        LOGGER.info("Preparing dataset %s -> %s", target.name, target.output_name)
        result = prepare_hf_dataset(
            target=target,
            output_cfg=output_cfg,
            processing_cfg=processing_cfg,
            splitting_cfg=splitting_cfg,
            max_samples=max_samples,
        )
        results.append(
            {
                "dataset_name": result.dataset_name,
                "output_name": result.output_name,
                "valid_samples": len(result.rows),
                "failed_samples": len(result.failures),
                "stats_path": str(result.stats_path),
                "failed_path": str(result.failed_path),
                "split_paths": {k: str(v) for k, v in result.split_paths.items()},
            }
        )
        LOGGER.info(
            "Prepared %s: %d valid, %d failed",
            result.dataset_name,
            len(result.rows),
            len(result.failures),
        )

    summary_path = resolve_path(output_cfg["metadata_dir"]) / "public_datasets_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Public dataset preparation complete. Summary: {summary_path}")
    for row in results:
        print(
            f"- {row['dataset_name']}: {row['valid_samples']} valid, {row['failed_samples']} failed, "
            f"stats={row['stats_path']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize public Hugging Face OCR datasets.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", default=None, help="Dataset name or output_name from config.")
    parser.add_argument("--all-enabled", action="store_true", help="Prepare all enabled datasets from config.")
    parser.add_argument("--max-samples", default=None, type=int, help="Optional debug limit per selected dataset.")
    args = parser.parse_args()
    run(args.config, args.dataset, args.all_enabled, args.max_samples)


if __name__ == "__main__":
    main()
