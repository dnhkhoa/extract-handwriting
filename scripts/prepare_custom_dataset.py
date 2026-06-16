from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create custom dataset folders and empty JSONL templates.")
    parser.add_argument("--root", default=Path("data/custom"), type=Path)
    args = parser.parse_args()

    root = args.root
    for directory in [root / "pages", root / "lines", root / "annotations"]:
        directory.mkdir(parents=True, exist_ok=True)

    page_template = root / "annotations" / "page_annotations.jsonl"
    line_template = root / "annotations" / "line_annotations.jsonl"
    if not page_template.exists():
        page_template.write_text(
            json.dumps(
                {
                    "page_id": "page_0001",
                    "image_path": "data/custom/pages/page_0001.png",
                    "paper_type": "blank",
                    "line_ids": ["line_0001"],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    if not line_template.exists():
        line_template.write_text(
            json.dumps(
                {
                    "line_id": "line_0001",
                    "image_path": "data/custom/lines/line_0001.png",
                    "page_id": "page_0001",
                    "paper_type": "blank",
                    "bbox": [0, 0, 100, 32],
                    "text": "Ví dụ chữ viết tay",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    print(f"Prepared dataset skeleton at {root}")


if __name__ == "__main__":
    main()
