from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import load_yaml_config, process_document  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dummy OCR pipeline on a sample image/PDF.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", default=ROOT / "outputs" / "sample_run", type=Path)
    parser.add_argument("--paper-type", default="auto", choices=["auto", "blank", "lined", "grid"])
    args = parser.parse_args()

    config = load_yaml_config(ROOT / "configs" / "default.yaml")
    result = process_document(args.input, args.output, args.paper_type, config=config)
    print(f"Wrote {result.json_path}")


if __name__ == "__main__":
    main()
