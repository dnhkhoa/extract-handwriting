from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.hf_viet_handwriting import SUPPORTED_DATASETS, load_hf_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicitly load supported Hugging Face datasets. Nothing downloads unless this script is run."
    )
    parser.add_argument("dataset", choices=sorted(SUPPORTED_DATASETS.keys()))
    parser.add_argument("--split", default=None)
    parser.add_argument("--streaming", action="store_true", help="Use HF streaming mode.")
    args = parser.parse_args()

    dataset = load_hf_dataset(args.dataset, split=args.split, streaming=args.streaming)
    print(dataset)


if __name__ == "__main__":
    main()
