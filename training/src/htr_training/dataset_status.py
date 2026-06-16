from __future__ import annotations

import argparse
from pathlib import Path

from htr_training.config import load_yaml, resolve_path
from htr_training.dataset import read_jsonl


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return -1
    return len(read_jsonl(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Show training dataset status.")
    parser.add_argument("--config", default=Path("training/configs/dataset.yaml"), type=Path)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    paths = cfg.get("paths", {})
    ann = resolve_path(paths.get("annotations_jsonl", "training/data/custom/annotations/line_annotations.jsonl"))
    prepared = resolve_path(paths.get("output_dir", "training/data/prepared"))
    lines_dir = resolve_path("training/data/custom/lines")
    image_count = len(list(lines_dir.glob("*"))) if lines_dir.exists() else 0
    print(f"Line images: {image_count} in {lines_dir}")
    print(f"Custom annotations: {_count_jsonl(ann)} rows in {ann}")
    for split in ["train", "val", "test"]:
        path = prepared / f"{split}.jsonl"
        print(f"{split}: {_count_jsonl(path)} rows in {path}")
    print("\nIf train/val are 0, add labeled line crops and run:")
    print("python -m htr_training.split_dataset --config training/configs/dataset.yaml")


if __name__ == "__main__":
    main()
