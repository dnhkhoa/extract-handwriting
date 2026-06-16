from __future__ import annotations

import cv2
import numpy as np

from src.preprocess.illumination import foreground_mask
from src.utils.image_utils import ImageArray, to_gray


def estimate_skew_angle(image: ImageArray, max_abs_angle: float = 12.0, min_pixels: int = 200) -> float:
    gray = to_gray(image)
    mask = foreground_mask(gray)
    points = cv2.findNonZero(mask)
    if points is None or len(points) < min_pixels:
        return 0.0

    rect = cv2.minAreaRect(points)
    angle = float(rect[-1])
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90

    if abs(angle) > max_abs_angle:
        return 0.0
    return angle


def rotate_bound(image: ImageArray, angle: float, border_value: int | tuple[int, int, int] = 255) -> ImageArray:
    if abs(angle) < 0.05:
        return image.copy()
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def deskew_image(image: ImageArray, max_abs_angle: float = 12.0) -> tuple[ImageArray, float]:
    angle = estimate_skew_angle(image, max_abs_angle=max_abs_angle)
    return rotate_bound(image, angle), angle
