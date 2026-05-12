from __future__ import annotations

import copy
import json
import math
import queue
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .config import EMOTION_LABELS, EMOTION_META

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
FER_ALIASES = {
    "angry": "Anger",
    "anger": "Anger",
    "contempt": "Contempt",
    "disgust": "Disgust",
    "fear": "Fear",
    "fearful": "Fear",
    "happy": "Happiness",
    "happiness": "Happiness",
    "neutral": "Neutral",
    "sad": "Sadness",
    "sadness": "Sadness",
    "surprise": "Surprise",
    "surprised": "Surprise",
}
FER_NUMERIC_LABELS = {
    "0": "Anger",
    "1": "Disgust",
    "2": "Fear",
    "3": "Happiness",
    "4": "Sadness",
    "5": "Surprise",
    "6": "Neutral",
}
FER_CLASS_ORDER = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"]


def normalize_label(raw: str) -> Optional[str]:
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    key = key.replace("_", "")
    if key in FER_NUMERIC_LABELS:
        return FER_NUMERIC_LABELS[key]
    for alias, target in FER_ALIASES.items():
        if key == alias.replace("_", ""):
            return target
    return None


@dataclass
class DatasetRecord:
    path: Path
    label_name: str
    label_index: int
    split: str = "all"


@dataclass
class DatasetSummary:
    root: Path
    total_images: int
    class_counts: Dict[str, int]
    splits: Dict[str, int]
    split_class_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    sample_records: List[DatasetRecord] = field(default_factory=list)
    image_mode: str = ""
    image_size: tuple[int, int] = (0, 0)


@dataclass
class TrainConfig:
    dataset_dir: Path
    output_dir: Path
    model_name: str = "mobilenet_v3_small"
    image_size: int = 96
    batch_size: int = 32
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer_name: str = "adamw"
    scheduler_name: str = "cosine"
    step_size: int = 4
    gamma: float = 0.5
    val_ratio: float = 0.2
    num_workers: int = 0
    seed: int = 42
    resume_from: Optional[Path] = None
    save_best_only: bool = True


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    elapsed_sec: float


@dataclass
class TrainingResult:
    best_val_acc: float
    best_epoch: int
    best_checkpoint: Path
    last_checkpoint: Path
    onnx_export_path: Optional[Path]
    metadata_path: Path
    history_path: Path
    summary_path: Path
    confusion_matrix_path: Path
    curves_path: Path
    class_names: List[str]
    total_epochs: int


def dataset_class_names(records: List[DatasetRecord]) -> list[str]:
    present = {record.label_name for record in records}
    if present.issubset(set(FER_CLASS_ORDER)):
        return [label for label in FER_CLASS_ORDER if label in present]
    return [label for label in EMOTION_LABELS if label in present]


def reindex_records(records: List[DatasetRecord], class_names: list[str]) -> list[DatasetRecord]:
    label_to_idx = {label: idx for idx, label in enumerate(class_names)}
    return [
        DatasetRecord(
            path=record.path,
            label_name=record.label_name,
            label_index=label_to_idx[record.label_name],
            split=record.split,
        )
        for record in records
    ]


class EmotionFolderDataset(Dataset):
    def __init__(self, records: List[DatasetRecord], image_size: int, augment: bool) -> None:
        self.records = records
        self.transform = self._build_transform(image_size, augment)

    @staticmethod
    def _build_transform(image_size: int, augment: bool) -> transforms.Compose:
        ops: list = [transforms.Resize((image_size, image_size))]
        if augment:
            ops.extend(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(8),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                ]
            )
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        image = Image.open(record.path).convert("RGB")
        return self.transform(image), record.label_index


class LightweightEmotionCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _scan_dataset_records(dataset_dir: Path) -> list[DatasetRecord]:
    split_names = {"train", "val", "valid", "validation", "test"}
    records: list[DatasetRecord] = []

    for file_path in dataset_dir.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        parts = [part for part in file_path.relative_to(dataset_dir).parts[:-1]]
        label_name: Optional[str] = None
        split_name = "all"
        for part in parts:
            candidate = normalize_label(part)
            if candidate and label_name is None:
                label_name = candidate
            lowered = part.lower()
            if lowered in split_names:
                split_name = "val" if lowered in {"val", "valid", "validation"} else lowered

        if label_name is None and parts:
            label_name = normalize_label(parts[-1])
        if label_name is None:
            continue

        records.append(
            DatasetRecord(
                path=file_path,
                label_name=label_name,
                label_index=EMOTION_LABELS.index(label_name),
                split=split_name,
            )
        )

    return records


def discover_dataset(dataset_dir: Path) -> DatasetSummary:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    records = _scan_dataset_records(dataset_dir)

    if not records:
        raise ValueError("No recognizable emotion dataset structure found in the selected directory.")

    class_counts = {label: 0 for label in EMOTION_LABELS}
    split_counts: dict[str, int] = {}
    split_class_counts: dict[str, dict[str, int]] = {}
    for record in records:
        class_counts[record.label_name] += 1
        split_counts[record.split] = split_counts.get(record.split, 0) + 1
        split_class_counts.setdefault(record.split, {})
        split_class_counts[record.split][record.label_name] = split_class_counts[record.split].get(record.label_name, 0) + 1

    sample_records = sorted(records, key=lambda item: str(item.path))[:48]
    image_mode = ""
    image_size = (0, 0)
    if sample_records:
        with Image.open(sample_records[0].path) as sample_image:
            image_mode = sample_image.mode
            image_size = sample_image.size
    return DatasetSummary(
        root=dataset_dir,
        total_images=len(records),
        class_counts={k: v for k, v in class_counts.items() if v > 0},
        splits=split_counts,
        split_class_counts=split_class_counts,
        sample_records=sample_records,
        image_mode=image_mode,
        image_size=image_size,
    )


def load_dataset_records(dataset_dir: Path) -> List[DatasetRecord]:
    return _scan_dataset_records(dataset_dir)


def build_model(model_name: str, num_classes: int, pretrained: bool) -> nn.Module:
    weights = None
    if model_name == "lightweight_cnn":
        return LightweightEmotionCNN(num_classes)
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if model_name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported model name: {model_name}")


def build_optimizer(config: TrainConfig, model: nn.Module) -> torch.optim.Optimizer:
    params = model.parameters()
    if config.optimizer_name == "sgd":
        return torch.optim.SGD(params, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    if config.optimizer_name == "adam":
        return torch.optim.Adam(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.optimizer_name == "adamw":
        return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")


def build_scheduler(config: TrainConfig, optimizer: torch.optim.Optimizer):
    if config.scheduler_name == "none":
        return None
    if config.scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, config.step_size), gamma=config.gamma)
    if config.scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    raise ValueError(f"Unsupported scheduler: {config.scheduler_name}")


def split_records(records: List[DatasetRecord], val_ratio: float, seed: int) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    split_values = {record.split for record in records}
    if "train" in split_values and "val" in split_values:
        train_records = [record for record in records if record.split == "train"]
        val_records = [record for record in records if record.split == "val"]
        return train_records, val_records
    if "train" in split_values and "test" in split_values:
        train_records = [record for record in records if record.split == "train"]
        val_records = [record for record in records if record.split == "test"]
        return train_records, val_records

    rng = random.Random(seed)
    grouped: dict[int, list[DatasetRecord]] = {}
    for record in records:
        grouped.setdefault(record.label_index, []).append(record)

    train_records: list[DatasetRecord] = []
    val_records: list[DatasetRecord] = []
    for class_records in grouped.values():
        shuffled = class_records[:]
        rng.shuffle(shuffled)
        val_count = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
        val_records.extend(shuffled[:val_count])
        train_records.extend(shuffled[val_count:] or shuffled[:1])
    return train_records, val_records


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_output_dir(base: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return base / f"train_run_{stamp}"


def save_training_curves(history: List[EpochMetrics], target_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [item.epoch for item in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, [item.train_loss for item in history], label="train_loss", color="#355C7D")
    axes[0].plot(epochs, [item.val_loss for item in history], label="val_loss", color="#E85D75")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(epochs, [item.train_acc for item in history], label="train_acc", color="#2A9D8F")
    axes[1].plot(epochs, [item.val_acc for item in history], label="val_acc", color="#F4A261")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(target_path, dpi=150)
    plt.close(fig)


def save_confusion_figure(matrix: np.ndarray, class_names: List[str], target_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color="#222222", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(target_path, dpi=150)
    plt.close(fig)


class TrainingController:
    def __init__(self) -> None:
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.events: "queue.Queue[dict]" = queue.Queue()
        self.active = False

    def start(self, config: TrainConfig) -> None:
        if self.active:
            raise RuntimeError("Training is already running.")
        self.stop_event.clear()
        self.events = queue.Queue()
        self.thread = threading.Thread(target=self._train_worker, args=(config,), daemon=True)
        self.active = True
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def poll_events(self) -> list[dict]:
        items: list[dict] = []
        while True:
            try:
                items.append(self.events.get_nowait())
            except queue.Empty:
                return items

    def _emit(self, event_type: str, **payload) -> None:
        self.events.put({"type": event_type, **payload})

    def _train_worker(self, config: TrainConfig) -> None:
        try:
            result = run_training(config, self.stop_event, self._emit)
            if result is None:
                self._emit("stopped", message="训练已停止，当前任务已安全结束。")
            else:
                self._emit("finished", result=result)
        except Exception as exc:
            self._emit("error", message=str(exc))
        finally:
            self.active = False


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    stop_event: Optional[threading.Event] = None,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    targets: list[int] = []
    preds: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            if stop_event is not None and stop_event.is_set():
                break
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            predicted = outputs.argmax(dim=1)
            total_correct += (predicted == labels).sum().item()
            total += labels.size(0)
            targets.extend(labels.cpu().tolist())
            preds.extend(predicted.cpu().tolist())
    return total_loss / max(1, total), total_correct / max(1, total), targets, preds


def run_training(
    config: TrainConfig,
    stop_event: threading.Event,
    emit: Callable[..., None],
) -> Optional[TrainingResult]:
    set_seed(config.seed)
    summary = discover_dataset(config.dataset_dir)
    all_records = load_dataset_records(config.dataset_dir)
    class_names = dataset_class_names(all_records)
    if len(class_names) < 2:
        raise ValueError("Need at least 2 emotion classes to train.")
    all_records = reindex_records(all_records, class_names)

    train_records, val_records = split_records(all_records, config.val_ratio, config.seed)
    if not train_records or not val_records:
        raise ValueError("Dataset split failed. Need both train and validation samples.")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = config.output_dir / "history.json"
    summary_path = config.output_dir / "summary.json"
    best_checkpoint = config.output_dir / "best_model.pt"
    last_checkpoint = config.output_dir / "last_model.pt"
    onnx_export_path = config.output_dir / "best_model.onnx"
    metadata_path = config.output_dir / "metadata.json"
    curves_path = config.output_dir / "training_curves.png"
    confusion_path = config.output_dir / "confusion_matrix.png"

    train_dataset = EmotionFolderDataset(train_records, config.image_size, augment=True)
    val_dataset = EmotionFolderDataset(val_records, config.image_size, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    device = torch.device("cpu")
    model = build_model(config.model_name, len(class_names), pretrained=config.resume_from is None)
    if config.resume_from:
        checkpoint = torch.load(config.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)

    best_state = copy.deepcopy(model.state_dict())
    best_acc = -math.inf
    best_epoch = 0
    history: list[EpochMetrics] = []

    def export_artifacts(export_model: nn.Module, final_val_loss: float, final_val_acc: float, export_targets: list[int], export_preds: list[int]) -> TrainingResult:
        matrix = confusion_matrix(export_targets, export_preds, labels=list(range(len(class_names))))
        exported_onnx_path: Optional[Path] = None
        try:
            import onnx  # noqa: F401

            dummy_input = torch.randn(1, 3, config.image_size, config.image_size, device=device)
            torch.onnx.export(
                export_model,
                dummy_input,
                onnx_export_path,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=12,
                dynamo=False,
            )
            exported_onnx_path = onnx_export_path
        except Exception as exc:
            emit("warning", message=f"ONNX 导出失败，已保留 PyTorch 权重继续使用：{exc}")
        save_training_curves(history, curves_path)
        save_confusion_figure(matrix, class_names, confusion_path)

        history_payload = [asdict(item) for item in history]
        history_path.write_text(json.dumps(history_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_payload = {
            "best_val_acc": best_acc,
            "best_epoch": best_epoch,
            "final_val_acc": final_val_acc,
            "final_val_loss": final_val_loss,
            "train_size": len(train_records),
            "val_size": len(val_records),
            "class_counts": summary.class_counts,
            "model_name": config.model_name,
            "dataset_dir": str(config.dataset_dir),
            "output_dir": str(config.output_dir),
            "emotion_meta": EMOTION_META,
            "class_names": class_names,
        }
        summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata_payload = {
            "class_names": class_names,
            "input_size": config.image_size,
            "image_mode": summary.image_mode,
            "output_kind": "classification",
            "model_name": config.model_name,
            "dataset_name": config.dataset_dir.name,
        }
        metadata_path.write_text(json.dumps(metadata_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return TrainingResult(
            best_val_acc=best_acc,
            best_epoch=best_epoch,
            best_checkpoint=best_checkpoint,
            last_checkpoint=last_checkpoint,
            onnx_export_path=exported_onnx_path,
            metadata_path=metadata_path,
            history_path=history_path,
            summary_path=summary_path,
            confusion_matrix_path=confusion_path,
            curves_path=curves_path,
            class_names=class_names,
            total_epochs=len(history),
        )

    emit(
        "dataset",
        total_images=summary.total_images,
        class_counts=summary.class_counts,
        splits=summary.splits,
        train_size=len(train_records),
        val_size=len(val_records),
    )

    for epoch in range(1, config.epochs + 1):
        if stop_event.is_set():
            break
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.0
        total_correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            if stop_event.is_set():
                break
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            predicted = outputs.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predicted == labels).sum().item()
            total += batch_size
            emit(
                "batch",
                epoch=epoch,
                batch=batch_idx,
                batches=len(train_loader),
                train_loss=total_loss / max(1, total),
                train_acc=total_correct / max(1, total),
                lr=optimizer.param_groups[0]["lr"],
            )

        if stop_event.is_set():
            break

        train_loss = total_loss / max(1, total)
        train_acc = total_correct / max(1, total)
        val_loss, val_acc, targets, preds = _evaluate(model, val_loader, criterion, device, stop_event)
        if stop_event.is_set():
            break
        if scheduler is not None:
            scheduler.step()

        epoch_metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            lr=optimizer.param_groups[0]["lr"],
            elapsed_sec=time.perf_counter() - epoch_start,
        )
        history.append(epoch_metrics)
        emit("epoch", metrics=asdict(epoch_metrics))

        checkpoint_payload = {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "config": asdict(config),
            "class_names": class_names,
        }
        torch.save(checkpoint_payload, last_checkpoint)

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(checkpoint_payload, best_checkpoint)
            emit("best", epoch=epoch, val_acc=val_acc, checkpoint=str(best_checkpoint))

    if stop_event.is_set():
        export_model = build_model(config.model_name, len(class_names), pretrained=False)
        export_model.load_state_dict(best_state if best_epoch > 0 else model.state_dict())
        export_model.to(device)
        export_model.eval()
        final_val_loss, final_val_acc, export_targets, export_preds = _evaluate(export_model, val_loader, criterion, device)
        checkpoint_payload = {
            "model_state": export_model.state_dict(),
            "epoch": best_epoch,
            "config": asdict(config),
            "class_names": class_names,
        }
        torch.save(checkpoint_payload, last_checkpoint)
        torch.save(checkpoint_payload, best_checkpoint)
        return export_artifacts(export_model, final_val_loss, final_val_acc, export_targets, export_preds)

    model.load_state_dict(best_state)
    val_loss, val_acc, targets, preds = _evaluate(model, val_loader, criterion, device, stop_event)
    if stop_event.is_set():
        return None
    return export_artifacts(model, val_loss, val_acc, targets, preds)
