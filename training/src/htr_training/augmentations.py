from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass
class AugmentationConfig:
    enabled: bool = True
    rotation_deg: float = 2.0
    brightness: float = 0.15
    contrast: float = 0.15
    gaussian_noise: float = 0.03
    blur_prob: float = 0.10
    perspective_prob: float = 0.15
    grid_noise_prob: float = 0.10

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "AugmentationConfig":
        return cls(**{k: v for k, v in (cfg or {}).items() if k in cls.__annotations__})


class SafeLineAugmenter:
    """Conservative line augmentations designed to preserve accents and thin strokes."""

    def __init__(self, config: AugmentationConfig) -> None:
        self.config = config

    def __call__(self, image: Image.Image) -> Image.Image:
        if not self.config.enabled:
            return image.convert("RGB")
        image = image.convert("RGB")
        image = self._brightness_contrast(image)
        image = self._rotate(image)
        if random.random() < self.config.perspective_prob:
            image = self._perspective(image)
        if random.random() < self.config.blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))
        image = self._noise(image)
        if random.random() < self.config.grid_noise_prob:
            image = self._paper_noise(image)
        return image

    def _brightness_contrast(self, image: Image.Image) -> Image.Image:
        b = 1.0 + random.uniform(-self.config.brightness, self.config.brightness)
        c = 1.0 + random.uniform(-self.config.contrast, self.config.contrast)
        image = ImageEnhance.Brightness(image).enhance(b)
        return ImageEnhance.Contrast(image).enhance(c)

    def _rotate(self, image: Image.Image) -> Image.Image:
        angle = random.uniform(-self.config.rotation_deg, self.config.rotation_deg)
        return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))

    @staticmethod
    def _perspective(image: Image.Image) -> Image.Image:
        arr = np.array(image)
        h, w = arr.shape[:2]
        max_shift_x = max(1, int(w * 0.015))
        max_shift_y = max(1, int(h * 0.06))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32(
            [
                [random.randint(0, max_shift_x), random.randint(0, max_shift_y)],
                [w - 1 - random.randint(0, max_shift_x), random.randint(0, max_shift_y)],
                [w - 1 - random.randint(0, max_shift_x), h - 1 - random.randint(0, max_shift_y)],
                [random.randint(0, max_shift_x), h - 1 - random.randint(0, max_shift_y)],
            ]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(arr, matrix, (w, h), borderValue=(255, 255, 255))
        return Image.fromarray(warped)

    def _noise(self, image: Image.Image) -> Image.Image:
        sigma = self.config.gaussian_noise
        if sigma <= 0:
            return image
        arr = np.asarray(image).astype(np.float32)
        noise = np.random.normal(0, sigma * 255.0, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    @staticmethod
    def _paper_noise(image: Image.Image) -> Image.Image:
        arr = np.asarray(image).copy()
        h, w = arr.shape[:2]
        color = random.randint(210, 238)
        if random.random() < 0.5:
            step = random.randint(24, 42)
            for y in range(random.randint(0, step), h, step):
                arr[max(0, y - 1) : min(h, y + 1), :, :] = np.minimum(arr[max(0, y - 1) : min(h, y + 1), :, :], color)
        else:
            step = random.randint(22, 38)
            for x in range(random.randint(0, step), w, step):
                arr[:, max(0, x - 1) : min(w, x + 1), :] = np.minimum(arr[:, max(0, x - 1) : min(w, x + 1), :], color)
            for y in range(random.randint(0, step), h, step):
                arr[max(0, y - 1) : min(h, y + 1), :, :] = np.minimum(arr[max(0, y - 1) : min(h, y + 1), :, :], color)
        return Image.fromarray(arr)
