from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.jsonl import read_jsonl


@dataclass
class DatasetPaths:
    root: Path
    pages_dir: Path
    lines_dir: Path
    page_annotations: Path
    line_annotations: Path


class CustomHandwritingDataset:
    """Reader for the project custom dataset layout."""

    def __init__(self, root: Path) -> None:
        self.paths = DatasetPaths(
            root=root,
            pages_dir=root / "pages",
            lines_dir=root / "lines",
            page_annotations=root / "annotations" / "page_annotations.jsonl",
            line_annotations=root / "annotations" / "line_annotations.jsonl",
        )
        self._validate_dirs()

    def _validate_dirs(self) -> None:
        for directory in [self.paths.pages_dir, self.paths.lines_dir, self.paths.root / "annotations"]:
            if not directory.exists():
                raise FileNotFoundError(f"Expected dataset directory not found: {directory}")

    def load_page_annotations(self) -> list[dict[str, Any]]:
        if not self.paths.page_annotations.exists():
            return []
        return read_jsonl(self.paths.page_annotations)

    def load_line_annotations(self) -> list[dict[str, Any]]:
        if not self.paths.line_annotations.exists():
            return []
        return read_jsonl(self.paths.line_annotations)
