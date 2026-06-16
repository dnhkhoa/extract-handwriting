from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from htr_training.config import load_yaml, resolve_path, save_yaml


def run(config_path: Path, checkpoint: Path, output: Path) -> None:
    cfg = load_yaml(config_path)
    checkpoint = resolve_path(checkpoint)
    output = resolve_path(output)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    try:
        from transformers import AutoProcessor, VisionEncoderDecoderModel
    except ImportError as exc:
        raise ImportError("Export requires transformers. Install training requirements first.") from exc

    model = VisionEncoderDecoderModel.from_pretrained(str(checkpoint))
    processor = AutoProcessor.from_pretrained(str(checkpoint))

    model_dir = output / "model"
    processor_dir = output / "processor"
    model_dir.mkdir(parents=True, exist_ok=True)
    processor_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))
    processor.save_pretrained(str(processor_dir))

    export_cfg = cfg.get("export", {})
    save_yaml(
        output / "config.yaml",
        {
            "model_name": export_cfg.get("model_name", "vietnamese-trocr-handwritten-line"),
            "checkpoint_source": str(checkpoint),
            "model_dir": "model",
            "processor_dir": "processor",
            "task": "vietnamese_handwritten_line_recognition",
            "input": "cropped RGB handwritten text line image",
        },
    )
    metrics_path = cfg.get("paths", {}).get("metrics_path")
    if metrics_path and resolve_path(metrics_path).exists():
        shutil.copy2(resolve_path(metrics_path), output / "metrics.json")
    else:
        (output / "metrics.json").write_text(
            json.dumps({"note": "No metrics file was available at export time."}, indent=2),
            encoding="utf-8",
        )
    (output / "README.md").write_text(
        "# Exported Vietnamese TrOCR Line Recognizer\n\n"
        "This exported artifact is for line-level handwritten OCR inference. "
        "Input images must be cropped text lines, not full A4 pages.\n\n"
        "Load `model/` with `VisionEncoderDecoderModel.from_pretrained` and "
        "`processor/` with `AutoProcessor.from_pretrained`.\n",
        encoding="utf-8",
    )
    print(f"Exported deployment model to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a TrOCR checkpoint for deployment.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
