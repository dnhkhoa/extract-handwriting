from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.report import evaluate_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OCR predictions against JSONL ground truth.")
    parser.add_argument("--pred", required=True, type=Path, help="Predictions JSONL.")
    parser.add_argument("--gt", required=True, type=Path, help="Ground-truth line annotations JSONL.")
    parser.add_argument("--output", default=Path("outputs/reports/evaluation"), type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_jsonl(args.pred, args.gt, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
