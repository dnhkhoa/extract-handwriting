from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from src.preprocess.deskew import deskew_image
from src.preprocess.illumination import correct_illumination, denoise, normalize_contrast
from src.preprocess.perspective import correct_perspective_if_possible
from src.utils.image_utils import ImageArray, imwrite, resize_long_side


@dataclass
class NormalizationResult:
    image: ImageArray
    normalized_gray: ImageArray
    resize_scale: float
    skew_angle: float
    page_boundary_found: bool


class DocumentNormalizer:
    def __init__(
        self,
        max_long_side: int = 2200,
        enable_perspective: bool = True,
        enable_deskew: bool = True,
    ) -> None:
        self.max_long_side = max_long_side
        self.enable_perspective = enable_perspective
        self.enable_deskew = enable_deskew

    def normalize(self, image: ImageArray, debug_dir: Path | None = None) -> NormalizationResult:
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_00_input.png", image)

        resized, scale = resize_long_side(image, self.max_long_side)
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_01_resized.png", resized)

        page = resized
        boundary_found = False
        if self.enable_perspective:
            page, quad = correct_perspective_if_possible(resized)
            boundary_found = quad is not None
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_02_perspective.png", page)

        illumination = correct_illumination(page)
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_03_illumination.png", illumination)

        contrast = normalize_contrast(denoise(illumination))
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_04_contrast.png", contrast)

        skew_angle = 0.0
        deskewed = contrast
        if self.enable_deskew:
            deskewed, skew_angle = deskew_image(contrast)
        if debug_dir is not None:
            imwrite(debug_dir / "normalization_05_deskewed.png", deskewed)

        bgr = cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)
        return NormalizationResult(
            image=bgr,
            normalized_gray=deskewed,
            resize_scale=scale,
            skew_angle=skew_angle,
            page_boundary_found=boundary_found,
        )
