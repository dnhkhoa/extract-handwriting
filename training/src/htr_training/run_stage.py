from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from htr_training.config import load_yaml
from htr_training.model_profiles import get_model_profile, is_large_profile
from htr_training.staged_training import run_stage, validate_stage_config


def _torch_stack() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required. Install training dependencies first.") from exc
    return torch


def hardware_check(config_path: Path, force_large: bool = False, skip_dry_run: bool = False) -> None:
    cfg = validate_stage_config(config_path)
    profile_name = str(cfg.get("model", {}).get("profile", "trocr_base_handwritten"))
    profile = get_model_profile(profile_name)
    torch = _torch_stack()
    if not torch.cuda.is_available():
        if is_large_profile(profile_name):
            raise RuntimeError("CUDA is unavailable; large-model training is not allowed.")
        if not bool(cfg.get("training", {}).get("allow_cpu", False)):
            raise RuntimeError("CUDA is unavailable and allow_cpu is false.")
        print("WARNING: CUDA unavailable. CPU fallback is only suitable for debugging.")
        return
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
    print(f"Model profile: {profile.name}; expected VRAM: {profile.expected_vram_gb:.1f} GB")
    if is_large_profile(profile_name):
        if vram_gb < 16 and not force_large:
            raise RuntimeError(
                "trocr-large selected but GPU VRAM is below 16GB. Re-run with --force-large only if you accept OOM risk."
            )
        if vram_gb < 20:
            if not force_large:
                raise RuntimeError(
                    "trocr-large selected on GPU below 20GB. Use --force-large to continue after reviewing config."
                )
            print("WARNING: trocr-large on <20GB VRAM. Expect OOM risk; reduce batch/max width if needed.")
    if not skip_dry_run:
        dry_run_memory_check(cfg, vram_gb, profile.expected_vram_gb)


def dry_run_memory_check(cfg: dict[str, Any], vram_gb: float, expected_vram_gb: float) -> None:
    train_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    batch = int(train_cfg.get("batch_size", 1))
    width = int(model_cfg.get("max_image_width", 1024))
    target = int(model_cfg.get("max_target_length", 192))
    print(
        "Dry-run memory check: "
        f"batch={batch}, max_image_width={width}, max_target_length={target}, expected_vram={expected_vram_gb:.1f}GB"
    )
    if vram_gb + 0.5 < expected_vram_gb:
        print("WARNING: available VRAM is below profile expectation; OOM is possible.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a staged Vietnamese handwritten OCR training config.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--resume-weights-only",
        action="store_true",
        help="Load model weights from the latest checkpoint without loading optimizer/scheduler state.",
    )
    parser.add_argument("--skip-dry-run", action="store_true")
    parser.add_argument("--force-large", action="store_true")
    args = parser.parse_args()
    hardware_check(args.config, force_large=args.force_large, skip_dry_run=args.skip_dry_run)
    run_stage(args.config, resume=args.resume, resume_weights_only=args.resume_weights_only)


if __name__ == "__main__":
    main()
