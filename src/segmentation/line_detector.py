from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.segmentation.line_sorter import LineBox, sort_line_boxes_reading_order
from src.utils.image_utils import ImageArray, draw_boxes, imwrite, to_gray


@dataclass
class LineDetectionResult:
    boxes: list[LineBox]
    binary: ImageArray
    debug_image: ImageArray


class LineDetector(ABC):
    @abstractmethod
    def detect(self, image: ImageArray, debug_dir: Path | None = None) -> LineDetectionResult:
        raise NotImplementedError


class OpenCVLineDetector(LineDetector):
    """Initial handwritten line detector using binarization, morphology and projections."""

    def __init__(
        self,
        min_line_height: int = 14,
        min_line_width_ratio: float = 0.05,
        merge_vertical_gap: int = 12,
    ) -> None:
        self.min_line_height = min_line_height
        self.min_line_width_ratio = min_line_width_ratio
        self.merge_vertical_gap = merge_vertical_gap

    def detect(self, image: ImageArray, debug_dir: Path | None = None) -> LineDetectionResult:
        gray = to_gray(image)
        binary_inv = self._binarize(gray)
        if debug_dir is not None:
            imwrite(debug_dir / "lines_00_binary_inv.png", binary_inv)

        morph = self._line_morphology(binary_inv, gray.shape[1])
        if debug_dir is not None:
            imwrite(debug_dir / "lines_01_morphology.png", morph)

        boxes = self._boxes_from_components(morph, binary_inv)
        boxes = self._merge_overlapping_rows(boxes)
        boxes = sort_line_boxes_reading_order(boxes)

        debug_image = draw_boxes(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), [b.bbox for b in boxes])
        if debug_dir is not None:
            imwrite(debug_dir / "lines_02_boxes.png", debug_image)
        return LineDetectionResult(boxes=boxes, binary=binary_inv, debug_image=debug_image)

    @staticmethod
    def _binarize(gray: ImageArray) -> ImageArray:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            13,
        )

    @staticmethod
    def _line_morphology(binary_inv: ImageArray, width: int) -> ImageArray:
        horizontal = max(20, width // 35)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal, 5))
        closed = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel, iterations=1)
        closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
        return closed

    def _boxes_from_components(self, morph: ImageArray, ink_mask: ImageArray) -> list[LineBox]:
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        page_h, page_w = morph.shape[:2]
        min_width = int(page_w * self.min_line_width_ratio)
        boxes: list[LineBox] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h < self.min_line_height or w < min_width:
                continue
            region = ink_mask[y : y + h, x : x + w]
            density = cv2.countNonZero(region) / max(1, w * h)
            if density < 0.01:
                continue
            x, y, w, h = self._tighten_to_ink(ink_mask, x, y, w, h)
            if h >= self.min_line_height:
                boxes.append(LineBox(x=x, y=y, w=w, h=h, score=min(1.0, density * 8)))
        return boxes

    @staticmethod
    def _tighten_to_ink(mask: ImageArray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        region = mask[y : y + h, x : x + w]
        points = cv2.findNonZero(region)
        if points is None:
            return x, y, w, h
        rx, ry, rw, rh = cv2.boundingRect(points)
        return x + rx, y + ry, rw, rh

    def _merge_overlapping_rows(self, boxes: list[LineBox]) -> list[LineBox]:
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: b.y)
        merged: list[LineBox] = []
        current = boxes[0]
        for box in boxes[1:]:
            gap = box.y - current.bottom
            overlap = min(current.bottom, box.bottom) - max(current.y, box.y)
            if gap <= self.merge_vertical_gap or overlap > 0:
                x1 = min(current.x, box.x)
                y1 = min(current.y, box.y)
                x2 = max(current.x + current.w, box.x + box.w)
                y2 = max(current.bottom, box.bottom)
                current = LineBox(
                    x=x1,
                    y=y1,
                    w=x2 - x1,
                    h=y2 - y1,
                    score=max(current.score, box.score),
                )
            else:
                merged.append(current)
                current = box
        merged.append(current)
        return merged


class LearnedLineDetectorPlaceholder(LineDetector):
    def detect(self, image: ImageArray, debug_dir: Path | None = None) -> LineDetectionResult:
        raise NotImplementedError(
            "Learned text-line detectors are intentionally adapter-only here. "
            "Implement this class for YOLO/DBNet/CRAFT outputs by returning LineDetectionResult."
        )
