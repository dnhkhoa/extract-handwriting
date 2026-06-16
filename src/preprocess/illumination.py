from __future__ import annotations

import cv2
import numpy as np

from src.utils.image_utils import ImageArray, to_gray


def correct_illumination(image: ImageArray, background_kernel: int = 35) -> ImageArray:
    gray = to_gray(image)
    kernel = max(3, background_kernel | 1)
    background = cv2.medianBlur(gray, kernel)
    corrected = cv2.divide(gray, background, scale=255)
    return corrected


def normalize_contrast(gray: ImageArray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)) -> ImageArray:
    if gray.ndim != 2:
        gray = to_gray(gray)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def denoise(gray: ImageArray) -> ImageArray:
    if gray.ndim != 2:
        gray = to_gray(gray)
    return cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)


def binarize(gray: ImageArray) -> ImageArray:
    if gray.ndim != 2:
        gray = to_gray(gray)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )


def foreground_mask(gray: ImageArray) -> ImageArray:
    binary = binarize(gray)
    return cv2.bitwise_not(binary)
