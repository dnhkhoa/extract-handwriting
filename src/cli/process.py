from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import load_yaml_config, process_document
from src.utils.logging_utils import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process a Vietnamese handwritten document.")
    parser.add_argument("--input", required=True, type=Path, help="Path to an image or PDF.")
    parser.add_argument("--paper-type", default="auto", choices=["auto", "blank", "lined", "grid"])
    parser.add_argument("--output", required=True, type=Path, help="Output run directory.")
    parser.add_argument("--config", default=Path("configs/default.yaml"), type=Path)
    parser.add_argument(
        "--recognizer",
        default=None,
        choices=["dummy", "vietocr", "trocr", "htr_vt"],
        help="Override recognizer from config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    config = load_yaml_config(args.config)
    if args.recognizer is not None:
        config.setdefault("recognition", {})["recognizer"] = args.recognizer
    result = process_document(
        input_path=args.input,
        output_dir=args.output,
        paper_type=args.paper_type,
        config=config,
    )
    print(f"Text: {result.text_path}")
    print(f"JSON: {result.json_path}")
    print(f"Predictions JSONL: {result.predictions_jsonl_path}")


if __name__ == "__main__":
    main()
