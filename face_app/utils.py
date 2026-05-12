from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont

from .config import get_annotation_font_candidates


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v)


def clamp(value: float, min_value: float = -1.0, max_value: float = 1.0) -> float:
    return max(min_value, min(max_value, value))


def ensure_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def pil_from_bgr(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(ensure_rgb(image_bgr))


def bgr_from_pil(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def fit_image_for_canvas(image: Image.Image, width: int, height: int) -> Image.Image:
    if width <= 1 or height <= 1:
        return image
    img_w, img_h = image.size
    scale = min(width / img_w, height / img_h)
    new_size = (max(1, int(img_w * scale)), max(1, int(img_h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def valence_label(value: float) -> str:
    if value >= 0.35:
        return "显著正性"
    if value >= 0.1:
        return "轻度正性"
    if value <= -0.35:
        return "显著负性"
    if value <= -0.1:
        return "轻度负性"
    return "近中性"


def arousal_label(value: float) -> str:
    if value >= 0.35:
        return "高唤醒"
    if value >= 0.1:
        return "中等唤醒"
    if value <= -0.35:
        return "低唤醒"
    if value <= -0.1:
        return "偏低唤醒"
    return "中性唤醒"


def get_ui_font(size: int, bold: bool = False) -> tuple:
    return ("Microsoft YaHei UI", size, "bold") if bold else ("Microsoft YaHei UI", size)


def get_annotation_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in get_annotation_font_candidates():
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def list_files(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes]

