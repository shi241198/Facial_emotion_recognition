from __future__ import annotations

import os
import sys
from pathlib import Path

EMOTION_LABELS = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
]

EMOTION_META = {
    "Anger": {"zh": "愤怒", "color": "#E85D75", "desc": "高唤醒、负性趋势"},
    "Contempt": {"zh": "轻蔑", "color": "#C06C84", "desc": "社会评价性负向情绪"},
    "Disgust": {"zh": "厌恶", "color": "#6C5B7B", "desc": "回避倾向明显"},
    "Fear": {"zh": "恐惧", "color": "#355C7D", "desc": "威胁感知增强"},
    "Happiness": {"zh": "快乐", "color": "#2A9D8F", "desc": "正性愉悦体验"},
    "Neutral": {"zh": "中性", "color": "#7A8C99", "desc": "情绪表达相对平稳"},
    "Sadness": {"zh": "悲伤", "color": "#457B9D", "desc": "低唤醒、负性趋势"},
    "Surprise": {"zh": "惊讶", "color": "#F4A261", "desc": "短时高唤醒反应"},
}

APP_BG = "#EDEDED"
PANEL_BG = "#F5F5F5"
CARD_BG = "#FFFFFF"
ACCENT = "#4F6D7A"
TEXT_MAIN = "#222222"
TEXT_MUTED = "#666666"
SUCCESS = "#5C8A5C"
WARNING = "#C18A3B"

DEFAULT_MODEL_NAME = "mobilevit_va_mtl.onnx"


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str) -> Path:
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    else:
        base = Path(__file__).resolve().parent.parent
    return base.joinpath(*parts)


def default_model_candidates() -> list[Path]:
    return [
        app_root() / "models" / DEFAULT_MODEL_NAME,
        Path.cwd() / "models" / DEFAULT_MODEL_NAME,
        resource_path("models", DEFAULT_MODEL_NAME),
    ]


def get_annotation_font_candidates() -> list[Path]:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    return [
        windir / "Fonts" / "msyh.ttc",
        windir / "Fonts" / "msyhbd.ttc",
        windir / "Fonts" / "simhei.ttf",
    ]
