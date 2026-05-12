from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import ImageDraw

from .config import EMOTION_LABELS, EMOTION_META, resource_path
from .training import build_model
from .utils import bgr_from_pil, clamp, get_annotation_font, pil_from_bgr, softmax


def get_face_cascade_path() -> Path:
    bundled = resource_path("assets", "haarcascade_frontalface_default.xml")
    if bundled.exists():
        return bundled

    cv2_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cv2_path.exists():
        return cv2_path

    raise FileNotFoundError(
        "Face detector not found. Expected bundled file at "
        f"{bundled} or OpenCV data file at {cv2_path}."
    )


@dataclass
class FaceAnalysis:
    bbox: Tuple[int, int, int, int]
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    valence: float
    arousal: float

    @property
    def zh_emotion(self) -> str:
        return EMOTION_META[self.emotion]["zh"]

    @property
    def secondary_emotion(self) -> Tuple[str, float]:
        ranked = sorted(self.probabilities.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) < 2:
            return self.emotion, self.confidence
        return ranked[1]

    @property
    def face_area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(1, x2 - x1) * max(1, y2 - y1)


class EmotionRecognizer:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        session_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.metadata = self._load_metadata(model_path)
        self.class_names = self.metadata.get("class_names", EMOTION_LABELS)
        self.output_kind = self.metadata.get("output_kind", "mtl")
        self.image_size = int(self.metadata.get("input_size") or self._infer_image_size() or 224)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    @staticmethod
    def _load_metadata(model_path: Path) -> dict:
        metadata_path = model_path.with_name("metadata.json")
        if metadata_path.exists():
            try:
                return json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _infer_image_size(self) -> int | None:
        if len(self.input_shape) >= 4:
            size = self.input_shape[-1]
            if isinstance(size, int):
                return size
        return None

    def preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(face_bgr, (self.image_size, self.image_size)).astype(np.float32) / 255.0
        normalized = (resized - self.mean) / self.std
        return np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32)

    def predict(self, face_bgr: np.ndarray) -> FaceAnalysis:
        outputs = self.session.run([self.output_name], {self.input_name: self.preprocess(face_bgr)})[0][0]
        emotion_count = len(self.class_names)
        emotion_logits = outputs[:emotion_count]
        probabilities = softmax(emotion_logits)
        best_idx = int(np.argmax(probabilities))
        valence_idx = emotion_count
        arousal_idx = valence_idx + 1
        has_affect_dims = self.output_kind == "mtl" or len(outputs) >= emotion_count + 2
        valence = clamp(float(outputs[valence_idx])) if has_affect_dims and len(outputs) > valence_idx else 0.0
        arousal = clamp(float(outputs[arousal_idx])) if has_affect_dims and len(outputs) > arousal_idx else 0.0
        return FaceAnalysis(
            bbox=(0, 0, face_bgr.shape[1], face_bgr.shape[0]),
            emotion=self.class_names[best_idx],
            confidence=float(probabilities[best_idx]),
            probabilities={label: float(prob) for label, prob in zip(self.class_names, probabilities)},
            valence=valence,
            arousal=arousal,
        )


class PTEmotionRecognizer:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.class_names = checkpoint.get("class_names", EMOTION_LABELS)
        config = checkpoint.get("config", {})
        model_name = config.get("model_name", "lightweight_cnn")
        self.image_size = int(config.get("image_size", 48))
        self.output_kind = "classification"
        self.model = build_model(model_name, len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def preprocess(self, face_bgr: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(face_bgr, (self.image_size, self.image_size)).astype(np.float32) / 255.0
        normalized = (resized - self.mean) / self.std
        return torch.from_numpy(np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32))

    def predict(self, face_bgr: np.ndarray) -> FaceAnalysis:
        with torch.no_grad():
            outputs = self.model(self.preprocess(face_bgr))[0].numpy()
        probabilities = softmax(outputs)
        best_idx = int(np.argmax(probabilities))
        return FaceAnalysis(
            bbox=(0, 0, face_bgr.shape[1], face_bgr.shape[0]),
            emotion=self.class_names[best_idx],
            confidence=float(probabilities[best_idx]),
            probabilities={label: float(prob) for label, prob in zip(self.class_names, probabilities)},
            valence=0.0,
            arousal=0.0,
        )


class FaceDetector:
    def __init__(self) -> None:
        cascade_path = get_face_cascade_path()
        self.detector = cv2.CascadeClassifier(str(cascade_path))
        if self.detector.empty():
            raise RuntimeError(f"Failed to load face detector: {cascade_path}")

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(60, 60),
        )
        results: List[Tuple[int, int, int, int]] = []
        for (x, y, w, h) in faces:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame_bgr.shape[1], x + w)
            y2 = min(frame_bgr.shape[0], y + h)
            results.append((x1, y1, x2, y2))
        return results


class EmotionAnalyzer:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        if model_path.suffix.lower() == ".onnx":
            self.recognizer = EmotionRecognizer(model_path)
        elif model_path.suffix.lower() in {".pt", ".pth"}:
            self.recognizer = PTEmotionRecognizer(model_path)
        else:
            raise ValueError(f"Unsupported model type: {model_path.suffix}")
        self.detector = FaceDetector()

    def analyze(self, frame_bgr: np.ndarray) -> List[FaceAnalysis]:
        faces = self.detector.detect(frame_bgr)
        analyses: List[FaceAnalysis] = []
        for bbox in faces:
            x1, y1, x2, y2 = self._expand_bbox(frame_bgr, bbox, padding_ratio=0.2)
            face = frame_bgr[y1:y2, x1:x2]
            if face.size == 0:
                continue
            analysis = self.recognizer.predict(face)
            analysis.bbox = (x1, y1, x2, y2)
            analyses.append(analysis)
        analyses.sort(key=lambda item: item.face_area, reverse=True)
        return analyses

    @staticmethod
    def _expand_bbox(
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding_ratio: float = 0.2,
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        pad_x = int(w * padding_ratio)
        pad_y = int(h * padding_ratio)
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(frame_bgr.shape[1], x2 + pad_x),
            min(frame_bgr.shape[0], y2 + pad_y),
        )

    @staticmethod
    def draw_annotations(frame_bgr: np.ndarray, analyses: List[FaceAnalysis]) -> np.ndarray:
        annotated_pil = pil_from_bgr(frame_bgr.copy())
        draw = ImageDraw.Draw(annotated_pil)
        font = get_annotation_font(20)
        for idx, face in enumerate(analyses, start=1):
            x1, y1, x2, y2 = face.bbox
            color_hex = EMOTION_META[face.emotion]["color"]
            color_bgr = tuple(int(color_hex[i : i + 2], 16) for i in (5, 3, 1))
            color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
            draw.rectangle((x1, y1, x2, y2), outline=color_rgb, width=3)
            label = f"{idx}号人脸 {face.zh_emotion} {face.confidence * 100:.1f}%"
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            box_y1 = max(0, y1 - text_h - 12)
            box_y2 = box_y1 + text_h + 8
            box_x2 = min(frame_bgr.shape[1], x1 + text_w + 16)
            draw.rectangle((x1, box_y1, box_x2, box_y2), fill=color_rgb)
            draw.text((x1 + 8, box_y1 + 4), label, font=font, fill=(255, 255, 255))
        return bgr_from_pil(annotated_pil)
