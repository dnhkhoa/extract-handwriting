from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.preprocess.illumination import denoise, normalize_contrast
from src.utils.image_utils import ImageArray, imwrite, to_gray


PaperType = str


@dataclass
class PaperCleaningResult:
    original_gray: ImageArray
    cleaned: ImageArray
    horizontal_mask: ImageArray | None
    vertical_mask: ImageArray | None
    paper_type: PaperType


class PaperCleaner:
    def __init__(self, remove_lines: bool = True) -> None:
        self.remove_lines = remove_lines

    def clean(self, image: ImageArray, paper_type: PaperType = "auto", debug_dir: Path | None = None) -> PaperCleaningResult:
        gray = normalize_contrast(denoise(to_gray(image)))
        detected_type = self._detect_type(gray) if paper_type == "auto" else paper_type
        if detected_type not in {"blank", "lined", "grid"}:
            raise ValueError("paper_type must be one of: auto, blank, lined, grid")

        horizontal_mask = None
        vertical_mask = None
        cleaned = gray.copy()
        if detected_type in {"lined", "grid"}:
            horizontal_mask = self._detect_horizontal_lines(gray)
            if self.remove_lines:
                cleaned = cv2.inpaint(cleaned, horizontal_mask, 3, cv2.INPAINT_TELEA)
        if detected_type == "grid":
            vertical_mask = self._detect_vertical_lines(gray)
            if self.remove_lines:
                cleaned = cv2.inpaint(cleaned, vertical_mask, 3, cv2.INPAINT_TELEA)

        result = PaperCleaningResult(
            original_gray=gray,
            cleaned=cleaned,
            horizontal_mask=horizontal_mask,
            vertical_mask=vertical_mask,
            paper_type=detected_type,
        )
        if debug_dir is not None:
            self.save_debug(result, debug_dir)
        return result

    def save_debug(self, result: PaperCleaningResult, debug_dir: Path) -> None:
        imwrite(debug_dir / "paper_00_original_gray.png", result.original_gray)
        imwrite(debug_dir / "paper_01_cleaned.png", result.cleaned)
        if result.horizontal_mask is not None:
            imwrite(debug_dir / "paper_horizontal_mask.png", result.horizontal_mask)
        if result.vertical_mask is not None:
            imwrite(debug_dir / "paper_vertical_mask.png", result.vertical_mask)

    def _detect_type(self, gray: ImageArray) -> PaperType:
        hmask = self._detect_horizontal_lines(gray)
        vmask = self._detect_vertical_lines(gray)
        area = gray.shape[0] * gray.shape[1]
        h_ratio = cv2.countNonZero(hmask) / area
        v_ratio = cv2.countNonZero(vmask) / area
        if h_ratio > 0.008 and v_ratio > 0.006:
            return "grid"
        if h_ratio > 0.008:
            return "lined"
        return "blank"

    @staticmethod
    def _binary_for_rule_detection(gray: ImageArray) -> ImageArray:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            12,
        )
        return binary

    def _detect_horizontal_lines(self, gray: ImageArray) -> ImageArray:
        binary = self._binary_for_rule_detection(gray)
        width = gray.shape[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 4), 1))
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        return mask

    def _detect_vertical_lines(self, gray: ImageArray) -> ImageArray:
        binary = self._binary_for_rule_detection(gray)
        height = gray.shape[0]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, height // 5)))
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        return mask
