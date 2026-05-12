from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class LiveMetricSeries:
    epochs: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)

    def append(self, metrics: dict) -> None:
        self.epochs.append(int(metrics["epoch"]))
        self.train_loss.append(float(metrics["train_loss"]))
        self.val_loss.append(float(metrics["val_loss"]))
        self.train_acc.append(float(metrics["train_acc"]))
        self.val_acc.append(float(metrics["val_acc"]))
        self.lr.append(float(metrics["lr"]))
