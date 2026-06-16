from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LineBox:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0
    line_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id,
            "bbox": [self.x, self.y, self.w, self.h],
            "score": self.score,
            "metadata": self.metadata,
        }


def sort_line_boxes_reading_order(boxes: list[LineBox]) -> list[LineBox]:
    if not boxes:
        return []

    heights = sorted(b.h for b in boxes)
    median_height = heights[len(heights) // 2]
    row_tolerance = max(8, int(median_height * 0.55))
    rows: list[list[LineBox]] = []

    for box in sorted(boxes, key=lambda b: (b.center_y, b.x)):
        placed = False
        for row in rows:
            row_center = sum(b.center_y for b in row) / len(row)
            if abs(box.center_y - row_center) <= row_tolerance:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered: list[LineBox] = []
    for row in sorted(rows, key=lambda r: min(b.y for b in r)):
        ordered.extend(sorted(row, key=lambda b: b.x))

    for idx, box in enumerate(ordered, start=1):
        box.line_id = box.line_id or f"line_{idx:04d}"
    return ordered
