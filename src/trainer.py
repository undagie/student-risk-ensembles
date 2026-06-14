"""Training loop, loss factory, threshold optimization, and binary metrics."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score, roc_curve,
)
from torch.utils.data import DataLoader

from .config import Config, cuda_housekeeping


def focal_loss(gamma: float = 2.0, alpha: float = 0.25,
               reduction: str = 'mean') -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Focal loss on raw logits (Lin et al. 2017)."""
    def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        fl = alpha_t * (1 - p_t).pow(gamma) * bce
        if reduction == 'mean':
            return fl.mean()
        if reduction == 'sum':
            return fl.sum()
        return fl
    return _loss


def class_balanced_loss(samples_per_class: List[int], beta: float = 0.9999
                        ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Class-balanced loss (Cui et al. CVPR 2019)."""
    eff_num = 1.0 - np.power(beta, np.asarray(samples_per_class, dtype=np.float64))
    weights = (1.0 - beta) / np.maximum(eff_num, 1e-12)
    weights = weights / weights.sum() * len(samples_per_class)
    w0, w1 = float(weights[0]), float(weights[1])

    def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per_sample = w1 * target + w0 * (1 - target)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        return (per_sample * bce).mean()
    return _loss


def make_loss(name: str, *, gamma: float = 2.0, alpha: float = 0.25,
              samples_per_class: Optional[List[int]] = None,
              beta: float = 0.9999) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Loss factory accepting 'focal', 'cb', or 'bce'."""
    name = name.lower()
    if name == 'focal':
        return focal_loss(gamma=gamma, alpha=alpha)
    if name == 'cb':
        if samples_per_class is None:
            raise ValueError("'cb' loss requires samples_per_class=[n0, n1]")
        return class_balanced_loss(samples_per_class, beta=beta)
    if name == 'bce':
        return lambda logits, target: F.binary_cross_entropy_with_logits(logits, target)
    raise ValueError(f'unknown loss {name!r}')


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                            criterion: str = 'youden') -> float:
    """Pick the threshold maximizing Youden's J or F1 over a 99-point grid."""
    if criterion == 'youden':
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        return float(thr[np.argmax(tpr - fpr)])
    if criterion == 'f1':
        grid = np.linspace(0.01, 0.99, 99)
        f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
        return float(grid[int(np.argmax(f1s))])
    raise ValueError(f'unknown criterion {criterion!r}')


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray,
                     threshold: float = 0.5) -> Dict[str, float]:
    """Full metric pack for one prediction set at a chosen threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        'threshold': float(threshold),
        'AUC-ROC': float(roc_auc_score(y_true, y_prob)),
        'AUC-PR': float(average_precision_score(y_true, y_prob)),
        'Accuracy': float((tp + tn) / len(y_true)),
        'BalancedAcc': float(balanced_accuracy_score(y_true, y_pred)),
        'F1': float(f1_score(y_true, y_pred, zero_division=0)),
        'MCC': float(matthews_corrcoef(y_true, y_pred)),
        'Sensitivity': float(tp / max(tp + fn, 1)),
        'Specificity': float(tn / max(tn + fp, 1)),
        'Brier': float(brier_score_loss(y_true, y_prob)),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }


@dataclass
class TrainerConfig:
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0
    patience: int = 15
    min_delta: float = 1e-4
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    monitor: str = 'AUC-ROC'
    save_best_to: Optional[str] = None
    verbose: int = 1


@dataclass
class TrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_metrics: List[Dict[str, float]] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)
    best_epoch: int = -1
    best_value: float = -np.inf


class Trainer:
    """PyTorch trainer assuming the model returns raw logits of shape (B,)."""

    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 *,
                 loss: str = 'focal',
                 loss_kwargs: Optional[dict] = None,
                 device: Optional[torch.device] = None,
                 config: Optional[TrainerConfig] = None):
        self.device = device or Config.DEVICE
        self.model = model.to(self.device).float()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or TrainerConfig()
        self.loss_fn = make_loss(loss, **(loss_kwargs or {}))
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.config.lr,
            weight_decay=self.config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max',
            factor=self.config.scheduler_factor,
            patience=self.config.scheduler_patience)
        self.history = TrainingHistory()

    def _train_one_epoch(self) -> float:
        self.model.train()
        running = 0.0
        n = 0
        for X, y in self.train_loader:
            X = X.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(X)
            loss = self.loss_fn(logits, y)
            loss.backward()
            if self.config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            running += float(loss.item()) * X.size(0)
            n += X.size(0)
        return running / max(n, 1)

    @torch.no_grad()
    def _validate(self) -> Tuple[float, np.ndarray, np.ndarray]:
        self.model.eval()
        running = 0.0
        n = 0
        probs, labels = [], []
        for X, y in self.val_loader:
            X = X.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            logits = self.model(X)
            loss = self.loss_fn(logits, y)
            running += float(loss.item()) * X.size(0)
            n += X.size(0)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(y.detach().cpu().numpy())
        return (running / max(n, 1),
                np.concatenate(labels).astype(np.int64),
                np.concatenate(probs).astype(np.float32))

    def fit(self, epochs: Optional[int] = None) -> TrainingHistory:
        epochs = epochs or self.config.epochs
        no_improve = 0
        best_state: Optional[dict] = None
        for ep in range(1, epochs + 1):
            tr_loss = self._train_one_epoch()
            val_loss, y_val, p_val = self._validate()
            val_metrics = evaluate_binary(y_val, p_val, threshold=0.5)
            current = val_metrics[self.config.monitor]

            self.scheduler.step(current)
            self.history.train_loss.append(tr_loss)
            self.history.val_loss.append(val_loss)
            self.history.val_metrics.append(val_metrics)
            self.history.lr.append(self.optimizer.param_groups[0]['lr'])

            improved = current > self.history.best_value + self.config.min_delta
            if improved:
                self.history.best_value = current
                self.history.best_epoch = ep
                best_state = {k: v.detach().cpu().clone()
                              for k, v in self.model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if self.config.verbose >= 1:
                tag = ' best' if improved else ''
                print(f'ep {ep:3d}/{epochs}  tr={tr_loss:.4f}  val={val_loss:.4f}'
                      f'  AUC={val_metrics["AUC-ROC"]:.4f}'
                      f'  F1={val_metrics["F1"]:.4f}'
                      f'  MCC={val_metrics["MCC"]:.4f}{tag}')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if no_improve >= self.config.patience:
                if self.config.verbose >= 1:
                    print(f'early stopping at epoch {ep} '
                          f'(best {self.config.monitor}={self.history.best_value:.4f} '
                          f'@ ep {self.history.best_epoch})')
                break

        if best_state is not None:
            self.model.load_state_dict(best_state, strict=True)
            self.model.to(self.device)
        if self.config.save_best_to:
            Path(self.config.save_best_to).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), self.config.save_best_to)
        cuda_housekeeping()
        return self.history

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Return (y_true, y_prob) for the given loader."""
        self.model.eval()
        probs, labels = [], []
        for X, y in loader:
            X = X.to(self.device, non_blocking=True)
            logits = self.model(X)
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(y.numpy())
        return (np.concatenate(labels).astype(np.int64),
                np.concatenate(probs).astype(np.float32))
