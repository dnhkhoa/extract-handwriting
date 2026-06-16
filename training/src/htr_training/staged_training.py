from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from htr_training.config import load_yaml, resolve_path, save_yaml
from htr_training.model_profiles import get_model_profile
from htr_training.train_trocr import run as run_trocr_training


def validate_stage_config(config_path: Path) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    profile_name = str(cfg.get("model", {}).get("profile", "trocr_base_handwritten"))
    profile = get_model_profile(profile_name)
    model_cfg = cfg.get("model", {})
    if profile.name == "htr_vt_research_placeholder":
        raise NotImplementedError(
            "HTR-VT is a research placeholder. Add a dedicated implementation or external repo integration before running."
        )
    if not model_cfg.get("name_or_path"):
        model_cfg["name_or_path"] = profile.model_name_or_path
    for required in ["train_jsonl", "val_jsonl"]:
        path_value = cfg.get("paths", {}).get(required)
        if not path_value:
            raise ValueError(f"Stage config missing paths.{required}: {config_path}")
        if not resolve_path(path_value).exists():
            raise FileNotFoundError(f"Stage dataset file not found for {required}: {resolve_path(path_value)}")
    return cfg


def run_stage(config_path: Path, resume: bool = False, resume_weights_only: bool = False) -> None:
    cfg = validate_stage_config(config_path)
    experiment_dir = resolve_path(cfg.get("paths", {}).get("experiment_dir", "training/experiments/stage"))
    experiment_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(experiment_dir / "stage_config_snapshot.yaml", cfg)
    (experiment_dir / "stage_profile.json").write_text(
        json.dumps(
            get_model_profile(str(cfg.get("model", {}).get("profile", "trocr_base_handwritten"))).__dict__,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    run_trocr_training(config_path, resume=resume, resume_weights_only=resume_weights_only)
