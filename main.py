from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import tkinter as tk
from PIL import Image, ImageTk
from sklearn.metrics import accuracy_score, confusion_matrix
from tkinter import filedialog, messagebox, ttk

from face_app.config import (
    ACCENT,
    APP_BG,
    CARD_BG,
    PANEL_BG,
    TEXT_MAIN,
    TEXT_MUTED,
    default_model_candidates,
    resource_path,
)
from face_app.inference import EmotionAnalyzer
from face_app.plots import LiveMetricSeries
from face_app.training import TrainingController, TrainConfig, build_model, default_output_dir, discover_dataset
from face_app.utils import arousal_label, fit_image_for_canvas, get_ui_font, pil_from_bgr, valence_label


def resolve_default_model() -> Optional[Path]:
    for candidate in default_model_candidates():
        if candidate.exists():
            return candidate
    return None


class RealtimeLineChart(tk.Canvas):
    def __init__(self, master: tk.Widget, title: str) -> None:
        super().__init__(master, bg=CARD_BG, highlightthickness=0, bd=0, height=220)
        self.title = title
        self.series: list[tuple[str, list[float], str]] = []
        self.bind("<Configure>", lambda _: self.redraw())

    def set_series(self, series: list[tuple[str, list[float], str]]) -> None:
        self.series = series
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        width = max(10, self.winfo_width())
        height = max(10, self.winfo_height())
        pad_l, pad_r, pad_t, pad_b = 46, 18, 26, 30
        chart_w = max(1, width - pad_l - pad_r)
        chart_h = max(1, height - pad_t - pad_b)
        self.create_text(14, 10, anchor="nw", text=self.title, fill=TEXT_MAIN, font=get_ui_font(11, bold=True))
        self.create_rectangle(pad_l, pad_t, pad_l + chart_w, pad_t + chart_h, outline="#DDDDDD")

        values = [v for _, data, _ in self.series for v in data]
        if not values:
            self.create_text(width / 2, height / 2, text="等待训练数据", fill=TEXT_MUTED, font=get_ui_font(11))
            return

        min_val = min(values)
        max_val = max(values)
        if abs(max_val - min_val) < 1e-9:
            max_val += 1.0
            min_val -= 1.0

        for idx in range(5):
            y = pad_t + chart_h * idx / 4
            value = max_val - (max_val - min_val) * idx / 4
            self.create_line(pad_l, y, pad_l + chart_w, y, fill="#F0F0F0")
            self.create_text(8, y, anchor="w", text=f"{value:.2f}", fill=TEXT_MUTED, font=("Consolas", 9))

        max_len = max(len(data) for _, data, _ in self.series)
        for step in range(max_len):
            x = pad_l + (chart_w * step / max(1, max_len - 1))
            self.create_line(x, pad_t + chart_h, x, pad_t + chart_h + 5, fill="#BBBBBB")
            self.create_text(x, pad_t + chart_h + 8, anchor="n", text=str(step + 1), fill=TEXT_MUTED, font=("Consolas", 8))

        legend_x = pad_l
        for name, data, color in self.series:
            self.create_rectangle(legend_x, 6, legend_x + 10, 16, fill=color, outline=color)
            self.create_text(legend_x + 16, 11, anchor="w", text=name, fill=TEXT_MAIN, font=get_ui_font(9))
            legend_x += 92
            if len(data) < 2:
                continue
            points: list[float] = []
            for idx, value in enumerate(data):
                x = pad_l + (chart_w * idx / max(1, len(data) - 1))
                y = pad_t + (max_val - value) * chart_h / (max_val - min_val)
                points.extend([x, y])
            self.create_line(*points, fill=color, width=2, smooth=True)
            for i in range(0, len(points), 2):
                self.create_oval(points[i] - 2, points[i + 1] - 2, points[i] + 2, points[i + 1] + 2, fill=color, outline=color)


class ScrollableFrame(ttk.Frame):
    def __init__(self, master: tk.Widget, style: str = "Card.TFrame") -> None:
        super().__init__(master, style=style)
        self.canvas = tk.Canvas(self, bg=CARD_BG, highlightthickness=0, bd=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style=style)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.inner.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

    def _on_frame_configure(self, _: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> None:
        if not self.winfo_ismapped():
            return
        delta = int(-event.delta / 120) if event.delta else 0
        if delta:
            self.canvas.yview_scroll(delta, "units")


class InferencePage(ttk.Frame):
    def __init__(self, master: ttk.Notebook, analyzer: Optional[EmotionAnalyzer], model_path: Optional[Path]) -> None:
        super().__init__(master, style="TFrame")
        self.analyzer = analyzer
        self.model_path = model_path
        self.cap: Optional[cv2.VideoCapture] = None
        self.running_camera = False
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.annotated_frame_bgr: Optional[np.ndarray] = None
        self.current_analyses = []
        self.current_image_path: Optional[Path] = None
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.batch_results = []
        self.gallery_photos: list[ImageTk.PhotoImage] = []

        self.status_var = tk.StringVar(value="请选择模型。")
        self.source_var = tk.StringVar(value="未加载")
        self.model_var = tk.StringVar(value=str(model_path) if model_path else "未选择模型")
        self.faces_var = tk.StringVar(value="检测到人脸：0")
        self.summary_var = tk.StringVar(value="等待分析结果")
        self.valence_var = tk.StringVar(value="Valence: --")
        self.arousal_var = tk.StringVar(value="Arousal: --")
        self.fps_var = tk.StringVar(value="FPS: --")
        self._build()

    def _build(self) -> None:
        self.columnconfigure(0, weight=7)
        self.columnconfigure(1, weight=5)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, style="Card.TFrame", padding=18)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))
        left.rowconfigure(1, weight=3)
        left.rowconfigure(2, weight=2)
        left.columnconfigure(0, weight=1)

        control_bar = ttk.Frame(left, style="Card.TFrame")
        control_bar.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for idx in range(4):
            control_bar.columnconfigure(idx, weight=1)
        ttk.Button(control_bar, text="选择模型", style="Ghost.TButton", command=self.choose_model).grid(row=0, column=0, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="打开图片", style="Accent.TButton", command=self.open_image).grid(row=0, column=1, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="批量推理文件夹", style="Ghost.TButton", command=self.run_folder_batch).grid(row=0, column=2, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="导出结果", style="Ghost.TButton", command=self.export_report).grid(row=0, column=3, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="打开摄像头", style="Ghost.TButton", command=self.start_camera).grid(row=1, column=0, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="暂停画面", style="Ghost.TButton", command=self.capture_current_frame).grid(row=1, column=1, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="停止摄像头", style="Ghost.TButton", command=self.stop_camera).grid(row=1, column=2, padx=4, pady=4, sticky="ew")
        ttk.Button(control_bar, text="重新分析", style="Ghost.TButton", command=self.reanalyze_current).grid(row=1, column=3, padx=4, pady=4, sticky="ew")

        self.preview_canvas = tk.Canvas(left, bg="#DCDCDC", highlightthickness=0, bd=0, relief="flat")
        self.preview_canvas.grid(row=1, column=0, sticky="nsew")
        self.preview_canvas.bind("<Configure>", lambda _: self.refresh_preview())

        gallery_card = ttk.Frame(left, style="Card.TFrame")
        gallery_card.grid(row=2, column=0, sticky="nsew", pady=(12, 0))
        gallery_card.rowconfigure(1, weight=1)
        gallery_card.columnconfigure(0, weight=1)
        ttk.Label(gallery_card, text="批量结果", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.gallery = ScrollableFrame(gallery_card, style="Card.TFrame")
        self.gallery.grid(row=1, column=0, sticky="nsew")

        right = ScrollableFrame(self, style="TFrame")
        right.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        right_inner = right.inner
        right_inner.columnconfigure(0, weight=1)

        overview = ttk.Frame(right, style="Card.TFrame", padding=18)
        overview.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        overview.columnconfigure(0, weight=1)
        overview.columnconfigure(1, weight=1)
        ttk.Label(overview, text="推理部署", style="Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        self._metric_row(overview, 1, "数据源", self.source_var)
        self._metric_row(overview, 2, "模型", self.model_var)
        self._metric_row(overview, 3, "检测统计", self.faces_var)
        self._metric_row(overview, 4, "实时性能", self.fps_var)

        summary = ttk.Frame(right, style="Card.TFrame", padding=18)
        summary.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(summary, text="结果", style="Section.TLabel").pack(anchor="w")
        ttk.Label(summary, textvariable=self.summary_var, style="Metric.TLabel", wraplength=460, justify="left").pack(anchor="w", pady=(10, 6))
        ttk.Label(summary, textvariable=self.valence_var).pack(anchor="w")
        ttk.Label(summary, textvariable=self.arousal_var).pack(anchor="w", pady=(4, 0))

        table_card = ttk.Frame(right, style="Card.TFrame", padding=18)
        table_card.grid(row=2, column=0, sticky="nsew")
        table_card.rowconfigure(1, weight=1)
        table_card.columnconfigure(0, weight=1)
        ttk.Label(table_card, text="情绪概率分布", style="Section.TLabel").pack(anchor="w", pady=(0, 10))
        columns = ("emotion", "label_zh", "probability", "descriptor")
        self.table = ttk.Treeview(table_card, columns=columns, show="headings", height=8)
        self.table.heading("emotion", text="Emotion")
        self.table.heading("label_zh", text="中文标签")
        self.table.heading("probability", text="Probability")
        self.table.heading("descriptor", text="情绪描述")
        self.table.column("emotion", width=92, anchor="center")
        self.table.column("label_zh", width=88, anchor="center")
        self.table.column("probability", width=110, anchor="center")
        self.table.column("descriptor", width=180, anchor="center")
        self.table.pack(fill="both", expand=True)

        status = ttk.Frame(self, style="Card.TFrame", padding=(18, 10))
        status.grid(row=1, column=0, columnspan=2, sticky="ew")
        ttk.Label(status, textvariable=self.status_var).pack(anchor="w")
        self.refresh_preview()

    def _metric_row(self, parent: ttk.Frame, row: int, title: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=title, style="MetaTitle.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Label(parent, textvariable=variable, style="MetaValue.TLabel").grid(row=row, column=1, sticky="w", pady=3)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def choose_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择模型",
            filetypes=[("Model Files", "*.onnx *.pt *.pth"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            self.analyzer = EmotionAnalyzer(Path(path))
            self.model_path = Path(path)
            class_count = len(self.analyzer.recognizer.class_names)
            input_size = self.analyzer.recognizer.image_size
            self.model_var.set(f"{self.model_path.name} | {class_count}类 | {input_size}x{input_size}")
            self.set_status("模型已切换，可直接进行推理部署与测试。")
        except Exception as exc:
            messagebox.showerror("模型加载失败", str(exc))

    def ensure_analyzer(self) -> bool:
        if self.analyzer is not None:
            return True
        messagebox.showwarning("未选择模型", "请先选择一个推理模型。")
        return False

    def open_image(self) -> None:
        if not self.ensure_analyzer():
            return
        path = filedialog.askopenfilename(
            title="选择待分析图片",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")],
        )
        if not path:
            return
        self.stop_camera()
        image_bgr = cv2.imread(path)
        if image_bgr is None:
            messagebox.showerror("读取失败", "无法读取所选图片，请检查文件格式。")
            return
        self.current_image_path = Path(path)
        self.source_var.set(self.current_image_path.name)
        self.process_frame(image_bgr, source_label=f"图片模式 | {self.current_image_path.name}")

    def run_folder_batch(self) -> None:
        if not self.ensure_analyzer():
            return
        folder = filedialog.askdirectory(title="选择批量推理文件夹")
        if not folder:
            return
        output_dir = filedialog.askdirectory(title="选择批量推理结果目录")
        if not output_dir:
            return

        suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        image_paths = [path for path in Path(folder).rglob("*") if path.is_file() and path.suffix.lower() in suffixes]
        if not image_paths:
            messagebox.showwarning("无图片", "所选目录下没有可推理的图片。")
            return

        result_rows: list[dict[str, str]] = []
        export_dir = Path(output_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        annotated_dir = export_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)

        processed = 0
        for image_path in image_paths:
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                result_rows.append({"image": str(image_path), "faces": "0", "top_emotion": "read_failed", "confidence": "0"})
                continue
            analyses = self.analyzer.analyze(image_bgr)
            annotated = self.analyzer.draw_annotations(image_bgr, analyses)
            cv2.imwrite(str(annotated_dir / image_path.name), annotated)
            if analyses:
                primary = analyses[0]
                result_rows.append(
                    {
                        "image": str(image_path),
                        "faces": str(len(analyses)),
                        "top_emotion": primary.emotion,
                        "confidence": f"{primary.confidence:.6f}",
                        "valence": f"{primary.valence:.6f}",
                        "arousal": f"{primary.arousal:.6f}",
                    }
                )
            else:
                result_rows.append({"image": str(image_path), "faces": "0", "top_emotion": "none", "confidence": "0", "valence": "0", "arousal": "0"})
            processed += 1
            self.set_status(f"批量推理中：{processed}/{len(image_paths)}")
            self.update_idletasks()

        csv_path = export_dir / "batch_inference_results.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "faces", "top_emotion", "confidence", "valence", "arousal"])
            writer.writeheader()
            writer.writerows(result_rows)

        self.batch_results = result_rows
        self.source_var.set(f"批量文件夹 | {Path(folder).name}")
        self.summary_var.set(f"批量推理完成，共处理 {len(image_paths)} 张图片，结果已导出。")
        self.faces_var.set(f"批量任务：{len(image_paths)} 张")
        self.set_status(f"批量推理完成：CSV={csv_path.name}，标注图保存在 annotated 目录。")
        self._populate_gallery(annotated_dir)

    def start_camera(self) -> None:
        if not self.ensure_analyzer():
            return
        if self.running_camera:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            messagebox.showerror("摄像头错误", "无法打开默认摄像头，请检查权限或设备连接。")
            return
        self.running_camera = True
        self.source_var.set("摄像头 0")
        self.set_status("摄像头已启动，正在进行实时情绪分析。")
        self._camera_loop()

    def _camera_loop(self) -> None:
        if not self.running_camera or self.cap is None:
            return
        success, frame = self.cap.read()
        if not success:
            self.stop_camera()
            self.set_status("摄像头读取中断。")
            return
        start_time = time.perf_counter()
        self.process_frame(frame, source_label="实时摄像头", update_status=False)
        elapsed = max(1e-6, time.perf_counter() - start_time)
        self.fps_var.set(f"FPS: {1.0 / elapsed:.1f}")
        self.after(30, self._camera_loop)

    def stop_camera(self) -> None:
        self.running_camera = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.fps_var.set("FPS: --")

    def capture_current_frame(self) -> None:
        if self.current_frame_bgr is None:
            self.set_status("当前没有可暂停的画面。")
            return
        self.stop_camera()
        self.process_frame(self.current_frame_bgr.copy(), source_label="冻结画面")
        self.set_status("已冻结当前画面并完成单帧精细分析。")

    def reanalyze_current(self) -> None:
        if not self.ensure_analyzer():
            return
        if self.current_frame_bgr is None:
            self.set_status("当前没有可重新分析的图像。")
            return
        source = "重新分析"
        if self.current_image_path is not None:
            source = f"重新分析 | {self.current_image_path.name}"
        self.process_frame(self.current_frame_bgr.copy(), source_label=source)

    def process_frame(self, frame_bgr: np.ndarray, source_label: str, update_status: bool = True) -> None:
        if self.analyzer is None:
            return
        self.current_frame_bgr = frame_bgr.copy()
        analyses = self.analyzer.analyze(frame_bgr)
        self.current_analyses = analyses
        self.annotated_frame_bgr = self.analyzer.draw_annotations(frame_bgr, analyses)
        self.refresh_preview()
        self.update_results(source_label)
        if update_status:
            self.set_status("分析完成：已更新图片标注、情绪概率和维度结果。")

    def refresh_preview(self) -> None:
        if self.annotated_frame_bgr is None:
            self.preview_canvas.delete("all")
            self.preview_canvas.create_text(
                40,
                40,
                anchor="nw",
                fill=TEXT_MUTED,
                font=get_ui_font(16),
                text="请选择模型，然后导入图片或打开摄像头开始推理。",
            )
            return
        canvas_w = max(1, self.preview_canvas.winfo_width())
        canvas_h = max(1, self.preview_canvas.winfo_height())
        image = pil_from_bgr(self.annotated_frame_bgr)
        display = fit_image_for_canvas(image, canvas_w, canvas_h)
        self.preview_photo = ImageTk.PhotoImage(display)
        self.preview_canvas.delete("all")
        offset_x = (canvas_w - display.size[0]) // 2
        offset_y = (canvas_h - display.size[1]) // 2
        self.preview_canvas.create_image(offset_x, offset_y, anchor="nw", image=self.preview_photo)

    def update_results(self, source_label: str) -> None:
        from face_app.config import EMOTION_META

        self.source_var.set(source_label)
        self.faces_var.set(f"检测到人脸：{len(self.current_analyses)}")
        for item in self.table.get_children():
            self.table.delete(item)

        if not self.current_analyses:
            self.summary_var.set("未检测到有效人脸，建议调整光照、角度或与摄像头距离。")
            self.valence_var.set("Valence: --")
            self.arousal_var.set("Arousal: --")
            return

        primary = self.current_analyses[0]
        self.summary_var.set(
            f"主导情绪为 {primary.zh_emotion} ({primary.emotion})，置信度 {primary.confidence * 100:.1f}%"
        )
        recognizer = self.analyzer.recognizer if self.analyzer is not None else None
        if recognizer is not None and recognizer.output_kind == "classification":
            self.valence_var.set("Valence: 当前模型未输出")
            self.arousal_var.set("Arousal: 当前模型未输出")
        else:
            self.valence_var.set(f"Valence: {primary.valence:+.3f} | {valence_label(primary.valence)}")
            self.arousal_var.set(f"Arousal: {primary.arousal:+.3f} | {arousal_label(primary.arousal)}")

        ranked = sorted(primary.probabilities.items(), key=lambda item: item[1], reverse=True)
        for emotion, prob in ranked:
            meta = EMOTION_META[emotion]
            self.table.insert("", "end", values=(emotion, meta["zh"], f"{prob * 100:.2f}%", meta["desc"]))

    def export_report(self) -> None:
        if self.annotated_frame_bgr is None:
            self.set_status("当前没有可导出的图片。")
            return
        target_dir = filedialog.askdirectory(title="选择导出目录")
        if not target_dir:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        image_path = Path(target_dir) / f"emotion_result_{stamp}.png"
        cv2.imwrite(str(image_path), self.annotated_frame_bgr)
        self.set_status(f"导出完成：{image_path.name}")

    def _populate_gallery(self, annotated_dir: Path) -> None:
        for child in self.gallery.inner.winfo_children():
            child.destroy()
        self.gallery_photos = []
        image_paths = sorted(annotated_dir.glob("*"))
        for idx, img_path in enumerate(image_paths[:60]):
            try:
                image = Image.open(img_path)
            except Exception:
                continue
            thumb = fit_image_for_canvas(image, 220, 160)
            photo = ImageTk.PhotoImage(thumb)
            self.gallery_photos.append(photo)
            card = ttk.Frame(self.gallery.inner, style="Card.TFrame", padding=6)
            card.grid(row=idx // 2, column=idx % 2, padx=6, pady=6, sticky="nsew")
            canvas = tk.Canvas(card, width=220, height=160, bg="#F7F7F7", highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            canvas.create_image(110, 80, image=photo)
            ttk.Label(card, text=img_path.name, style="MetaTitle.TLabel").pack(anchor="w", pady=(6, 0))


class TrainPage(ttk.Frame):
    def __init__(self, master: ttk.Notebook) -> None:
        super().__init__(master, style="TFrame")
        self.controller = TrainingController()
        self.metric_series = LiveMetricSeries()
        self.dataset_summary = None
        self.latest_result = None
        default_fer_dir = Path(__file__).resolve().parent / "FER-2013"

        self.dataset_dir_var = tk.StringVar(value=str(default_fer_dir) if default_fer_dir.exists() else "")
        self.output_dir_var = tk.StringVar()
        self.resume_var = tk.StringVar()
        self.model_name_var = tk.StringVar(value="lightweight_cnn")
        self.batch_size_var = tk.StringVar(value="32")
        self.epochs_var = tk.StringVar(value="8")
        self.lr_var = tk.StringVar(value="0.001")
        self.weight_decay_var = tk.StringVar(value="0.0001")
        self.image_size_var = tk.StringVar(value="48")
        self.val_ratio_var = tk.StringVar(value="0.2")
        self.optimizer_var = tk.StringVar(value="adamw")
        self.scheduler_var = tk.StringVar(value="cosine")
        self.step_size_var = tk.StringVar(value="4")
        self.gamma_var = tk.StringVar(value="0.5")
        self.train_status_var = tk.StringVar(value="等待训练。")
        self.dataset_info_var = tk.StringVar(value="尚未扫描数据集")
        self.best_info_var = tk.StringVar(value="最优结果：--")
        self.batch_info_var = tk.StringVar(value="训练进度：--")
        self.curves_photo: Optional[ImageTk.PhotoImage] = None
        self.confusion_photo: Optional[ImageTk.PhotoImage] = None

        self._build()
        self.after(400, self._poll_training_events)

    def _build(self) -> None:
        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.rowconfigure(0, weight=1)

        left = ScrollableFrame(self, style="Card.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))
        left_inner = left.inner
        right = ScrollableFrame(self, style="TFrame")
        right.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        right_inner = right.inner
        right_inner.columnconfigure(0, weight=1)

        left_inner.configure(padding=16)
        ttk.Label(left_inner, text="训练配置", style="Section.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        for idx in range(3):
            left_inner.columnconfigure(idx, weight=1)

        self._labeled_entry(left_inner, 1, "数据集目录", self.dataset_dir_var, self.choose_dataset_dir, "选择")
        self._labeled_entry(left_inner, 2, "输出目录", self.output_dir_var, self.choose_output_dir, "选择")
        self._labeled_entry(left_inner, 3, "继续训练模型", self.resume_var, self.choose_resume_model, "选择")
        self._combo(left_inner, 4, "模型骨干", self.model_name_var, ["lightweight_cnn", "mobilenet_v3_small", "resnet18", "efficientnet_b0"])
        self._entry(left_inner, 5, "输入尺寸", self.image_size_var)
        self._entry(left_inner, 6, "批大小", self.batch_size_var)
        self._entry(left_inner, 7, "训练轮数", self.epochs_var)
        self._entry(left_inner, 8, "学习率", self.lr_var)
        self._entry(left_inner, 9, "权重衰减", self.weight_decay_var)
        self._entry(left_inner, 10, "验证比例", self.val_ratio_var)
        self._combo(left_inner, 11, "优化器", self.optimizer_var, ["adamw", "adam", "sgd"])
        self._combo(left_inner, 12, "调度器", self.scheduler_var, ["cosine", "step", "none"])
        self._entry(left_inner, 13, "Step Size", self.step_size_var)
        self._entry(left_inner, 14, "Gamma", self.gamma_var)

        btn_bar = ttk.Frame(left_inner, style="Card.TFrame")
        btn_bar.grid(row=15, column=0, columnspan=3, sticky="ew", pady=(16, 0))
        btn_bar.columnconfigure(0, weight=1)
        btn_bar.columnconfigure(1, weight=1)
        btn_bar.columnconfigure(2, weight=1)
        ttk.Button(btn_bar, text="扫描并预览数据集", style="Ghost.TButton", command=self.scan_dataset).grid(row=0, column=0, padx=4, sticky="ew")
        ttk.Button(btn_bar, text="开始自动训练", style="Accent.TButton", command=self.start_training).grid(row=0, column=1, padx=4, sticky="ew")
        ttk.Button(btn_bar, text="停止训练", style="Ghost.TButton", command=self.stop_training).grid(row=0, column=2, padx=4, sticky="ew")

        preview_card = ttk.Frame(left_inner, style="Card.TFrame", padding=(0, 14, 0, 0))
        preview_card.grid(row=16, column=0, columnspan=3, sticky="nsew")
        preview_card.columnconfigure(0, weight=1)
        ttk.Label(preview_card, text="数据集预览", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(preview_card, textvariable=self.dataset_info_var, wraplength=380, justify="left").grid(row=1, column=0, sticky="w", pady=(8, 8))
        self.dataset_preview = ttk.Treeview(preview_card, columns=("label", "path"), show="headings", height=10)
        self.dataset_preview.heading("label", text="类别")
        self.dataset_preview.heading("path", text="样本路径")
        self.dataset_preview.column("label", width=80, anchor="center")
        self.dataset_preview.column("path", width=300, anchor="w")
        self.dataset_preview.grid(row=2, column=0, sticky="nsew")

        summary_card = ttk.Frame(right_inner, style="Card.TFrame", padding=16)
        summary_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(summary_card, text="训练状态", style="Section.TLabel").pack(anchor="w")
        ttk.Label(summary_card, textvariable=self.train_status_var, style="Metric.TLabel", wraplength=760, justify="left").pack(anchor="w", pady=(8, 6))
        ttk.Label(summary_card, textvariable=self.batch_info_var).pack(anchor="w")
        ttk.Label(summary_card, textvariable=self.best_info_var).pack(anchor="w", pady=(4, 0))

        chart_row = ttk.Frame(right_inner, style="TFrame")
        chart_row.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        chart_row.columnconfigure(0, weight=1)
        chart_row.columnconfigure(1, weight=1)
        self.loss_chart = RealtimeLineChart(chart_row, "Loss 曲线")
        self.loss_chart.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.acc_chart = RealtimeLineChart(chart_row, "Accuracy 曲线")
        self.acc_chart.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        result_card = ttk.Frame(right_inner, style="Card.TFrame", padding=16)
        result_card.grid(row=2, column=0, sticky="nsew")
        result_card.columnconfigure(0, weight=1)
        result_card.columnconfigure(1, weight=1)
        result_card.rowconfigure(1, weight=1)
        result_card.rowconfigure(3, weight=1)
        ttk.Label(result_card, text="训练结果", style="Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        self.curves_canvas = tk.Canvas(result_card, bg="#F7F7F7", highlightthickness=0, height=300)
        self.curves_canvas.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 12))
        ttk.Label(result_card, text="混淆矩阵", style="Section.TLabel").grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 12))
        self.confusion_canvas = tk.Canvas(result_card, bg="#F7F7F7", highlightthickness=0, height=300)
        self.confusion_canvas.grid(row=3, column=0, columnspan=2, sticky="nsew")

    def _labeled_entry(self, parent: ttk.Frame, row: int, title: str, variable: tk.StringVar, command, button_text: str) -> None:
        ttk.Label(parent, text=title, style="MetaTitle.TLabel").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4, padx=4)
        ttk.Button(parent, text=button_text, style="Ghost.TButton", command=command).grid(row=row, column=2, sticky="ew", pady=4)

    def _entry(self, parent: ttk.Frame, row: int, title: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=title, style="MetaTitle.TLabel").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, columnspan=2, sticky="ew", pady=4, padx=(4, 0))

    def _combo(self, parent: ttk.Frame, row: int, title: str, variable: tk.StringVar, values: list[str]) -> None:
        ttk.Label(parent, text=title, style="MetaTitle.TLabel").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Combobox(parent, textvariable=variable, values=values, state="readonly").grid(row=row, column=1, columnspan=2, sticky="ew", pady=4, padx=(4, 0))

    def choose_dataset_dir(self) -> None:
        path = filedialog.askdirectory(title="选择数据集目录")
        if not path:
            return
        self.dataset_dir_var.set(path)
        if not self.output_dir_var.get():
            self.output_dir_var.set(str(default_output_dir(Path(path).parent)))

    def choose_output_dir(self) -> None:
        path = filedialog.askdirectory(title="选择训练输出目录")
        if path:
            self.output_dir_var.set(path)

    def choose_resume_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择继续训练的 PyTorch 权重",
            filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("All Files", "*.*")],
        )
        if path:
            self.resume_var.set(path)

    def scan_dataset(self) -> None:
        dataset_dir = self.dataset_dir_var.get().strip()
        if not dataset_dir:
            messagebox.showwarning("缺少目录", "请先选择数据集目录。")
            return
        try:
            summary = discover_dataset(Path(dataset_dir))
        except Exception as exc:
            messagebox.showerror("数据集扫描失败", str(exc))
            return

        self.dataset_summary = summary
        for item in self.dataset_preview.get_children():
            self.dataset_preview.delete(item)
        for record in summary.sample_records:
            self.dataset_preview.insert("", "end", values=(record.label_name, str(record.path.relative_to(summary.root))))

        classes_text = "，".join(f"{k}:{v}" for k, v in summary.class_counts.items())
        splits_text = "，".join(f"{k}:{v}" for k, v in summary.splits.items())
        split_lines = []
        for split_name in ("train", "val", "test", "all"):
            if split_name in summary.split_class_counts:
                class_line = "，".join(f"{k}:{v}" for k, v in summary.split_class_counts[split_name].items())
                split_lines.append(f"{split_name}: {class_line}")
        if summary.image_size != (0, 0):
            self.image_size_var.set(str(summary.image_size[0]))
        self.dataset_info_var.set(
            f"总样本 {summary.total_images} 张\n"
            f"图像规格：{summary.image_mode} {summary.image_size[0]}x{summary.image_size[1]}\n"
            f"类别统计：{classes_text}\n"
            f"划分识别：{splits_text or '未内置划分，将自动切分'}\n"
            f"{chr(10).join(split_lines)}"
        )
        self.train_status_var.set(f"数据集扫描完成，已按样本规格自动设置输入尺寸为 {self.image_size_var.get()}。")

    def _build_train_config(self) -> TrainConfig:
        dataset_dir = Path(self.dataset_dir_var.get().strip())
        output_dir = Path(self.output_dir_var.get().strip() or default_output_dir(dataset_dir.parent))
        resume_path = Path(self.resume_var.get().strip()) if self.resume_var.get().strip() else None
        return TrainConfig(
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            model_name=self.model_name_var.get().strip(),
            image_size=int(self.image_size_var.get().strip()),
            batch_size=int(self.batch_size_var.get().strip()),
            epochs=int(self.epochs_var.get().strip()),
            learning_rate=float(self.lr_var.get().strip()),
            weight_decay=float(self.weight_decay_var.get().strip()),
            optimizer_name=self.optimizer_var.get().strip(),
            scheduler_name=self.scheduler_var.get().strip(),
            step_size=int(self.step_size_var.get().strip()),
            gamma=float(self.gamma_var.get().strip()),
            val_ratio=float(self.val_ratio_var.get().strip()),
            resume_from=resume_path,
        )

    def start_training(self) -> None:
        try:
            config = self._build_train_config()
        except Exception as exc:
            messagebox.showerror("训练参数错误", str(exc))
            return
        if not config.dataset_dir.exists():
            messagebox.showerror("目录不存在", f"数据集目录不存在：{config.dataset_dir}")
            return
        self.metric_series = LiveMetricSeries()
        self._refresh_live_charts()
        self.best_info_var.set("最优结果：--")
        self.batch_info_var.set("训练进度：--")
        self.train_status_var.set("训练已启动，正在初始化数据与模型。")
        try:
            self.controller.start(config)
        except Exception as exc:
            messagebox.showerror("无法启动训练", str(exc))

    def stop_training(self) -> None:
        if not self.controller.active:
            self.train_status_var.set("当前没有正在运行的训练任务。")
            return
        self.controller.stop()
        self.train_status_var.set("已请求停止训练，等待当前批次安全结束。")

    def _poll_training_events(self) -> None:
        for event in self.controller.poll_events():
            event_type = event["type"]
            if event_type == "dataset":
                self.train_status_var.set(
                    f"数据集载入完成：训练 {event['train_size']} 张，验证 {event['val_size']} 张。"
                )
            elif event_type == "batch":
                self.batch_info_var.set(
                    f"训练进度：Epoch {event['epoch']} Batch {event['batch']}/{event['batches']} | "
                    f"loss={event['train_loss']:.4f} acc={event['train_acc'] * 100:.2f}% lr={event['lr']:.6f}"
                )
            elif event_type == "epoch":
                self.metric_series.append(event["metrics"])
                metrics = event["metrics"]
                self.train_status_var.set(
                    f"Epoch {metrics['epoch']} 完成 | train_acc={metrics['train_acc'] * 100:.2f}% "
                    f"val_acc={metrics['val_acc'] * 100:.2f}% val_loss={metrics['val_loss']:.4f}"
                )
                self._refresh_live_charts()
            elif event_type == "best":
                self.best_info_var.set(
                    f"最优结果：Epoch {event['epoch']} | val_acc={event['val_acc'] * 100:.2f}% | {event['checkpoint']}"
                )
            elif event_type == "warning":
                self.train_status_var.set(event["message"])
            elif event_type == "stopped":
                self.train_status_var.set(event["message"])
                self.best_info_var.set("最优结果：训练已手动停止")
            elif event_type == "finished":
                self.latest_result = event["result"]
                self.train_status_var.set(
                    f"训练结束：最佳验证精度 {self.latest_result.best_val_acc * 100:.2f}% ，第 {self.latest_result.best_epoch} 轮。"
                )
                self.best_info_var.set(
                    f"最优结果：pt={self.latest_result.best_checkpoint} | onnx={self.latest_result.onnx_export_path or '未导出'} | meta={self.latest_result.metadata_path.name}"
                )
                self._show_result_images()
                notebook = self.master
                if hasattr(notebook, "test_page"):
                    target_model = self.latest_result.onnx_export_path or self.latest_result.best_checkpoint
                    notebook.test_page.model_path_var.set(str(target_model))
                    notebook.test_page.model_type_var.set("onnx" if self.latest_result.onnx_export_path else "pt")
            elif event_type == "error":
                self.train_status_var.set(f"训练失败：{event['message']}")
                messagebox.showerror("训练失败", event["message"])
        self.after(400, self._poll_training_events)

    def _refresh_live_charts(self) -> None:
        self.loss_chart.set_series(
            [
                ("train_loss", self.metric_series.train_loss, "#355C7D"),
                ("val_loss", self.metric_series.val_loss, "#E85D75"),
            ]
        )
        self.acc_chart.set_series(
            [
                ("train_acc", self.metric_series.train_acc, "#2A9D8F"),
                ("val_acc", self.metric_series.val_acc, "#F4A261"),
            ]
        )

    def _show_result_images(self) -> None:
        if self.latest_result is None:
            return
        self._draw_image_on_canvas(self.curves_canvas, self.latest_result.curves_path)
        self._draw_image_on_canvas(self.confusion_canvas, self.latest_result.confusion_matrix_path)

    def _draw_image_on_canvas(self, canvas: tk.Canvas, image_path: Path) -> None:
        canvas.delete("all")
        if not image_path.exists():
            canvas.create_text(20, 20, anchor="nw", text="结果图未生成", fill=TEXT_MUTED, font=get_ui_font(11))
            return
        image = Image.open(image_path)
        display = fit_image_for_canvas(image, max(200, canvas.winfo_width() or 400), max(200, canvas.winfo_height() or 280))
        photo = ImageTk.PhotoImage(display)
        canvas.create_image(10, 10, anchor="nw", image=photo)
        canvas.image = photo


class TestPage(ttk.Frame):
    def __init__(self, master: ttk.Notebook, inference_page: InferencePage) -> None:
        super().__init__(master, style="TFrame")
        self.inference_page = inference_page
        default_test_dir = Path(__file__).resolve().parent / "FER-2013" / "test"
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.test_dir_var = tk.StringVar(value=str(default_test_dir) if default_test_dir.exists() else "")
        self.model_path_var = tk.StringVar()
        self.model_type_var = tk.StringVar(value="onnx")
        self.result_var = tk.StringVar(value="等待评估。")
        self._build()

    def _build(self) -> None:
        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, style="Card.TFrame", padding=16)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))
        right = ttk.Frame(self, style="Card.TFrame", padding=16)
        right.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        ttk.Label(left, text="推理测试", style="Section.TLabel").pack(anchor="w")
        ttk.Label(left, text="测试目录", style="MetaTitle.TLabel").pack(anchor="w", pady=(10, 4))
        row1 = ttk.Frame(left, style="Card.TFrame")
        row1.pack(fill="x")
        row1.columnconfigure(0, weight=1)
        ttk.Entry(row1, textvariable=self.test_dir_var).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(row1, text="选择目录", style="Ghost.TButton", command=self.choose_test_dir).grid(row=0, column=1, padx=(4, 0))

        ttk.Label(left, text="测试模型", style="MetaTitle.TLabel").pack(anchor="w", pady=(12, 4))
        row2 = ttk.Frame(left, style="Card.TFrame")
        row2.pack(fill="x")
        row2.columnconfigure(0, weight=1)
        ttk.Entry(row2, textvariable=self.model_path_var).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(row2, text="选择模型", style="Ghost.TButton", command=self.choose_model_file).grid(row=0, column=1, padx=(4, 0))

        type_row = ttk.Frame(left, style="Card.TFrame")
        type_row.pack(fill="x", pady=(10, 0))
        ttk.Radiobutton(type_row, text="ONNX", variable=self.model_type_var, value="onnx").pack(side="left")
        ttk.Radiobutton(type_row, text="PyTorch", variable=self.model_type_var, value="pt").pack(side="left", padx=(12, 0))
        ttk.Button(type_row, text="开始测试", style="Accent.TButton", command=self.run_test).pack(side="right")

        ttk.Label(left, textvariable=self.result_var, style="Metric.TLabel", wraplength=360, justify="left").pack(anchor="w", pady=(16, 8))
        self.detail_table = ttk.Treeview(left, columns=("metric", "value"), show="headings", height=12)
        self.detail_table.heading("metric", text="Metric")
        self.detail_table.heading("value", text="Value")
        self.detail_table.column("metric", width=120, anchor="center")
        self.detail_table.column("value", width=180, anchor="center")
        self.detail_table.pack(fill="both", expand=True)

        ttk.Label(right, text="测试图表", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.result_canvas = tk.Canvas(right, bg="#F7F7F7", highlightthickness=0)
        self.result_canvas.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.result_canvas.bind("<Configure>", lambda _: self._redraw_placeholder())
        self._redraw_placeholder()

    def choose_test_dir(self) -> None:
        path = filedialog.askdirectory(title="选择测试目录")
        if path:
            self.test_dir_var.set(path)

    def choose_model_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择测试模型",
            filetypes=[("Model Files", "*.onnx *.pt *.pth"), ("All Files", "*.*")],
        )
        if path:
            self.model_path_var.set(path)
            suffix = Path(path).suffix.lower()
            self.model_type_var.set("onnx" if suffix == ".onnx" else "pt")
            self.result_var.set(f"已选择 {self.model_type_var.get().upper()} 模型。")

    def run_test(self) -> None:
        test_dir = Path(self.test_dir_var.get().strip())
        if not test_dir.exists():
            messagebox.showwarning("目录不存在", "请先选择测试目录。")
            return
        model_path = Path(self.model_path_var.get().strip()) if self.model_path_var.get().strip() else None
        if model_path is None or not model_path.exists():
            messagebox.showwarning("未选择模型", "请先选择测试模型。")
            return

        try:
            if self.model_type_var.get() == "onnx":
                class_names, y_true, y_pred = self._evaluate_onnx(model_path, test_dir)
            else:
                class_names, y_true, y_pred = self._evaluate_pt(model_path, test_dir)
        except Exception as exc:
            self.result_var.set(f"测试失败：{exc}")
            messagebox.showerror("测试失败", str(exc))
            return

        if not y_true:
            messagebox.showwarning("无样本", "测试目录下没有可评估样本。")
            return

        for item in self.detail_table.get_children():
            self.detail_table.delete(item)
        acc = accuracy_score(y_true, y_pred)
        matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        self.result_var.set(f"样本数：{len(y_true)}\n准确率：{acc * 100:.2f}%\n模型类型：{self.model_type_var.get().upper()}")
        self.detail_table.insert("", "end", values=("samples", len(y_true)))
        self.detail_table.insert("", "end", values=("accuracy", f"{acc * 100:.2f}%"))
        for idx, name in enumerate(class_names):
            class_total = int((np.array(y_true) == idx).sum())
            class_correct = int(((np.array(y_true) == idx) & (np.array(y_pred) == idx)).sum())
            class_acc = (class_correct / class_total * 100.0) if class_total else 0.0
            self.detail_table.insert("", "end", values=(name, f"{class_acc:.2f}%"))
        self._draw_confusion_image(matrix, class_names)

    def _evaluate_onnx(self, model_path: Path, test_dir: Path) -> tuple[list[str], list[int], list[int]]:
        recognizer = self.inference_page.analyzer.recognizer if self.inference_page.analyzer and self.inference_page.model_path == model_path else None
        if recognizer is None:
            analyzer = EmotionAnalyzer(model_path)
            recognizer = analyzer.recognizer
        class_names = list(recognizer.class_names)
        label_to_idx = {label: idx for idx, label in enumerate(class_names)}
        y_true: list[int] = []
        y_pred: list[int] = []
        for img_path in sorted(test_dir.rglob("*.jpg")):
            true_label = img_path.parent.name
            if true_label.isdigit():
                fer_map = {"0": "Anger", "1": "Disgust", "2": "Fear", "3": "Happiness", "4": "Sadness", "5": "Surprise", "6": "Neutral"}
                true_label = fer_map.get(true_label, true_label)
            if true_label not in label_to_idx:
                continue
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                continue
            analysis = recognizer.predict(image_bgr)
            y_true.append(label_to_idx[true_label])
            y_pred.append(label_to_idx[analysis.emotion])
        return class_names, y_true, y_pred

    def _evaluate_pt(self, model_path: Path, test_dir: Path) -> tuple[list[str], list[int], list[int]]:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        class_names = checkpoint.get("class_names") or ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"]
        config = checkpoint.get("config", {})
        model_name = config.get("model_name", "lightweight_cnn")
        image_size = int(config.get("image_size", 48))
        model = build_model(model_name, len(class_names), pretrained=False)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        label_to_idx = {label: idx for idx, label in enumerate(class_names)}
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        y_true: list[int] = []
        y_pred: list[int] = []
        fer_map = {"0": "Anger", "1": "Disgust", "2": "Fear", "3": "Happiness", "4": "Sadness", "5": "Surprise", "6": "Neutral"}
        for img_path in sorted(test_dir.rglob("*.jpg")):
            true_label = fer_map.get(img_path.parent.name, img_path.parent.name)
            if true_label not in label_to_idx:
                continue
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                continue
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (image_size, image_size)).astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(resized, (2, 0, 1)))
            tensor = ((tensor - mean) / std).unsqueeze(0)
            with torch.no_grad():
                pred = int(model(tensor).argmax(dim=1).item())
            y_true.append(label_to_idx[true_label])
            y_pred.append(pred)
        return list(class_names), y_true, y_pred

    def _draw_confusion_image(self, matrix: np.ndarray, class_names: list[str]) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_title("Test Confusion Matrix")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        temp_path = Path("tmp_test_confusion.png")
        fig.savefig(temp_path, dpi=150)
        plt.close(fig)
        image = Image.open(temp_path)
        display = fit_image_for_canvas(image, max(200, self.result_canvas.winfo_width()), max(200, self.result_canvas.winfo_height()))
        self.preview_photo = ImageTk.PhotoImage(display)
        self.result_canvas.delete("all")
        self.result_canvas.create_image(10, 10, anchor="nw", image=self.preview_photo)

    def _redraw_placeholder(self) -> None:
        if self.preview_photo is not None:
            return
        self.result_canvas.delete("all")
        self.result_canvas.create_text(
            30,
            30,
            anchor="nw",
            text="在左侧选择图片并执行测试，右侧展示标注结果。",
            fill=TEXT_MUTED,
            font=get_ui_font(12),
        )


class EmotionWorkbenchApp:
    def __init__(self, root: tk.Tk, analyzer: Optional[EmotionAnalyzer], model_path: Optional[Path]) -> None:
        self.root = root
        self.root.title("人脸情绪识别教学工作台")
        self.root.geometry("1520x940")
        self.root.minsize(1320, 860)
        self.root.configure(bg=APP_BG)
        self._configure_style()
        self._build(analyzer, model_path)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _configure_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=PANEL_BG, foreground=TEXT_MAIN, fieldbackground=CARD_BG)
        style.configure("TFrame", background=PANEL_BG)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("TLabel", background=PANEL_BG, foreground=TEXT_MAIN, font=get_ui_font(11))
        style.configure("Title.TLabel", background=APP_BG, foreground=TEXT_MAIN, font=get_ui_font(22, bold=True))
        style.configure("Subtitle.TLabel", background=APP_BG, foreground=TEXT_MUTED, font=get_ui_font(11))
        style.configure("Section.TLabel", background=CARD_BG, foreground=TEXT_MAIN, font=get_ui_font(13, bold=True))
        style.configure("Metric.TLabel", background=CARD_BG, foreground=ACCENT, font=("Consolas", 12, "bold"))
        style.configure("MetaTitle.TLabel", background=CARD_BG, foreground=TEXT_MUTED, font=get_ui_font(10))
        style.configure("MetaValue.TLabel", background=CARD_BG, foreground=TEXT_MAIN, font=get_ui_font(10))
        style.configure("Accent.TButton", background=ACCENT, foreground="#FFFFFF", borderwidth=1, relief="solid", font=get_ui_font(10, bold=True), padding=(14, 8))
        style.map("Accent.TButton", background=[("active", "#5E7E8A")], foreground=[("disabled", "#D0D0D0")])
        style.configure("Ghost.TButton", background="#E6E6E6", foreground=TEXT_MAIN, borderwidth=1, relief="solid", font=get_ui_font(10), padding=(14, 8))
        style.map("Ghost.TButton", background=[("active", "#DADADA")])
        style.configure("TNotebook", background=APP_BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.layout("TNotebook.Tab", [])
        style.configure("Nav.TRadiobutton", background="#D9D9D9", foreground=TEXT_MAIN, font=get_ui_font(11, bold=True), padding=(18, 12))
        style.map("Nav.TRadiobutton", background=[("selected", ACCENT), ("active", "#CFCFCF")], foreground=[("selected", "#FFFFFF"), ("active", TEXT_MAIN)])
        style.configure("Treeview", background=CARD_BG, fieldbackground=CARD_BG, foreground=TEXT_MAIN, rowheight=28)
        style.configure("Treeview.Heading", background="#ECECEC", foreground=TEXT_MAIN, font=get_ui_font(10, bold=True))
        style.map("Treeview", background=[("selected", "#D7E1E6")], foreground=[("selected", TEXT_MAIN)])

    def _build(self, analyzer: Optional[EmotionAnalyzer], model_path: Optional[Path]) -> None:
        header = ttk.Frame(self.root, style="TFrame", padding=(24, 20, 24, 14))
        header.pack(fill="x")
        ttk.Label(header, text="人脸情绪识别课堂展示工作台", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="", style="Subtitle.TLabel").pack(anchor="w", pady=(2, 0))

        self.nav_var = tk.StringVar(value="inference")
        nav_bar = ttk.Frame(self.root, style="TFrame", padding=(20, 0, 20, 12))
        nav_bar.pack(fill="x")
        for idx in range(3):
            nav_bar.columnconfigure(idx, weight=1)
        ttk.Radiobutton(nav_bar, text="推理部署", value="inference", variable=self.nav_var, style="Nav.TRadiobutton", command=self._sync_nav).grid(row=0, column=0, padx=6, sticky="ew")
        ttk.Radiobutton(nav_bar, text="训练", value="train", variable=self.nav_var, style="Nav.TRadiobutton", command=self._sync_nav).grid(row=0, column=1, padx=6, sticky="ew")
        ttk.Radiobutton(nav_bar, text="推理测试", value="test", variable=self.nav_var, style="Nav.TRadiobutton", command=self._sync_nav).grid(row=0, column=2, padx=6, sticky="ew")

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        self.notebook = notebook
        self.inference_page = InferencePage(notebook, analyzer, model_path)
        self.train_page = TrainPage(notebook)
        self.test_page = TestPage(notebook, self.inference_page)
        notebook.test_page = self.test_page
        notebook.add(self.inference_page, text="推理部署")
        notebook.add(self.train_page, text="训练")
        notebook.add(self.test_page, text="推理测试")
        notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _sync_nav(self) -> None:
        mapping = {"inference": 0, "train": 1, "test": 2}
        self.notebook.select(mapping[self.nav_var.get()])

    def _on_tab_changed(self, _: tk.Event) -> None:
        idx = self.notebook.index(self.notebook.select())
        mapping = {0: "inference", 1: "train", 2: "test"}
        self.nav_var.set(mapping[idx])

    def on_close(self) -> None:
        self.inference_page.stop_camera()
        self.train_page.stop_training()
        self.root.destroy()


def run_self_test(analyzer: EmotionAnalyzer, image_path: Path) -> int:
    if not image_path.exists():
        print(f"[ERROR] Test image not found: {image_path}")
        return 1
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"[ERROR] Unable to read image: {image_path}")
        return 1
    analyses = analyzer.analyze(image_bgr)
    print(f"[INFO] image={image_path.name}")
    print(f"[INFO] faces={len(analyses)}")
    if not analyses:
        print("[WARN] No face detected.")
        return 2
    primary = analyses[0]
    ranked = sorted(primary.probabilities.items(), key=lambda item: item[1], reverse=True)
    print(
        "[RESULT] primary="
        f"{primary.emotion}({primary.zh_emotion}) "
        f"confidence={primary.confidence * 100:.2f}% "
        f"valence={primary.valence:+.3f} "
        f"arousal={primary.arousal:+.3f}"
    )
    print("[DETAIL] top3=" + ", ".join(f"{label}:{prob * 100:.2f}%" for label, prob in ranked[:3]))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Face emotion recognition classroom workbench")
    parser.add_argument("--model", default=str(resolve_default_model() or ""))
    parser.add_argument("--self-test", action="store_true", help="Run a command-line smoke test")
    parser.add_argument("--image", default=str(resource_path("test.jpg")), help="Image path used for self-test")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    analyzer = None
    model_path = Path(args.model) if args.model else None
    if model_path and model_path.exists():
        try:
            analyzer = EmotionAnalyzer(model_path)
        except Exception as exc:
            print(f"[ERROR] Failed to initialize analyzer: {exc}")
            if args.self_test:
                return 1
            model_path = None
    elif args.self_test:
        print("[ERROR] Self-test requires a valid ONNX model path.")
        return 1

    if args.self_test:
        return run_self_test(analyzer, Path(args.image))  # type: ignore[arg-type]

    root = tk.Tk()
    app = EmotionWorkbenchApp(root, analyzer, model_path)
    del app
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
