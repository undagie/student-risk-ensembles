"""Baseline classifiers for the model benchmark in Experiment 1.

The unified `BaselineClassifier` API lets the benchmark notebook treat
sklearn, gradient boosting, and torch models the same way. Heavy dependencies
(TabNet, XGBoost, LightGBM, CatBoost) are imported lazily so a missing
package only errors when actually used.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from ._deep_components import (BahdanauAttention, FeatureBranch,
                                FeatureTokenizer, TemporalBranch,
                                TransformerBlock)
from .data import Splits, TabularDataset
from .trainer import Trainer, TrainerConfig


class BaselineClassifier(ABC):
    """Sklearn-style binary classifier returning a probability for class 1."""

    name: str = 'base'

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> 'BaselineClassifier':
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ...

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


class SklearnEstimator(BaselineClassifier):
    """Wrap any sklearn classifier exposing predict_proba."""

    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.estimator.fit(X_train, y_train)
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1].astype(np.float32)


class GradientBoostingEstimator(BaselineClassifier):
    """Wrap XGBoost, LightGBM, or CatBoost with optional early stopping on val."""

    def __init__(self, kind: str, name: str, **kwargs):
        self.kind = kind.lower()
        self.name = name
        self.kwargs = kwargs
        self.estimator: Any = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if self.kind == 'xgboost':
            from xgboost import XGBClassifier
            params = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                          eval_metric='auc', tree_method='hist',
                          early_stopping_rounds=20 if X_val is not None else None)
            params.update(self.kwargs)
            self.estimator = XGBClassifier(**params)
            fit_kw = {'verbose': False}
            if X_val is not None:
                fit_kw['eval_set'] = [(X_val, y_val)]
            self.estimator.fit(X_train, y_train, **fit_kw)
        elif self.kind == 'lightgbm':
            from lightgbm import LGBMClassifier, early_stopping
            params = dict(n_estimators=500, learning_rate=0.05,
                          num_leaves=31, verbose=-1)
            params.update(self.kwargs)
            self.estimator = LGBMClassifier(**params)
            fit_kw = {}
            if X_val is not None:
                fit_kw['eval_set'] = [(X_val, y_val)]
                fit_kw['callbacks'] = [early_stopping(20, verbose=False)]
            self.estimator.fit(X_train, y_train, **fit_kw)
        elif self.kind == 'catboost':
            from catboost import CatBoostClassifier
            params = dict(iterations=500, learning_rate=0.05, depth=6,
                          eval_metric='AUC', verbose=False,
                          early_stopping_rounds=20 if X_val is not None else None)
            params.update(self.kwargs)
            self.estimator = CatBoostClassifier(**params)
            fit_kw = {}
            if X_val is not None:
                fit_kw['eval_set'] = (X_val, y_val)
            self.estimator.fit(X_train, y_train, **fit_kw)
        else:
            raise ValueError(f'unknown kind {self.kind!r}')
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)[:, 1].astype(np.float32)


class CNNOnly(nn.Module):
    """Two 1D-CNN blocks plus global average pool and a binary head."""

    def __init__(self, n_features: int, cnn_filters: int = 128, dropout: float = 0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, cnn_filters, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.conv2 = nn.Conv1d(cnn_filters, cnn_filters * 2, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(cnn_filters * 2)
        self.head = nn.Sequential(
            nn.Linear(cnn_filters * 2, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1).transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.mean(dim=-1)
        return self.head(x).squeeze(-1)


class LSTMOnly(nn.Module):
    """Two stacked LSTMs reading a 1-step sequence, last-state head."""

    def __init__(self, n_features: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, hidden, batch_first=True)
        self.lstm2 = nn.LSTM(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x, _ = self.lstm1(x); x = self.drop(x)
        x, _ = self.lstm2(x); x = self.drop(x)
        return self.head(x.squeeze(1)).squeeze(-1)


class CNNLSTMBahdanau(nn.Module):
    """Legacy temporal backbone: CNN-LSTM with Bahdanau attention head."""

    def __init__(self, n_features: int, cnn_filters: int = 128,
                 lstm_units: int = 128, attn_units: int = 64, dropout: float = 0.3):
        super().__init__()
        self.branch = TemporalBranch(n_features, cnn_filters=cnn_filters,
                                     lstm_units=lstm_units, attn_units=attn_units,
                                     dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(lstm_units, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx, _ = self.branch(x)
        return self.head(ctx).squeeze(-1)


class FTTransformerPure(nn.Module):
    """Plain FT-Transformer with a binary head."""

    def __init__(self, n_features: int, d_token: int = 64,
                 n_heads: int = 4, n_blocks: int = 3, dropout: float = 0.3):
        super().__init__()
        self.branch = FeatureBranch(n_features, d_token=d_token,
                                    n_heads=n_heads, n_blocks=n_blocks,
                                    dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(d_token, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.branch(x)).squeeze(-1)


class InterSampleAttention(nn.Module):
    """SAINT's contribution: MHA across the batch axis for each feature token."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.3):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_swap = x.transpose(0, 1)
        attn_out, _ = self.mha(x_swap, x_swap, x_swap, need_weights=False)
        return self.ln(x_swap + attn_out).transpose(0, 1)


class SAINTLike(nn.Module):
    """Feature-wise transformer interleaved with inter-sample attention.

    A simplified SAINT (Somepalli et al. 2021) without CutMix or contrastive
    pretraining. Each block applies self-attention across feature tokens,
    then attention across samples in the batch.
    """

    def __init__(self, n_features: int, d_token: int = 64,
                 n_heads: int = 4, n_blocks: int = 3, dropout: float = 0.3):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token=d_token)
        self.feat_blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_token * 2, dropout)
            for _ in range(n_blocks)
        ])
        self.inter_blocks = nn.ModuleList([
            InterSampleAttention(d_token, n_heads, dropout)
            for _ in range(n_blocks)
        ])
        self.ln = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokenizer(x)
        for fb, ib in zip(self.feat_blocks, self.inter_blocks):
            h = fb(h)
            h = ib(h)
        h = self.ln(h)[:, 0, :]
        return self.head(h).squeeze(-1)


class TorchClassifier(BaselineClassifier):
    """Wrap any torch model returning shape-(B,) logits as a BaselineClassifier."""

    def __init__(self, model_fn, name: str, *,
                 loss: str = 'focal',
                 loss_kwargs: Optional[dict] = None,
                 trainer_config: Optional[TrainerConfig] = None,
                 batch_size: Optional[int] = None,
                 device: Optional[torch.device] = None):
        self.model_fn = model_fn
        self.name = name
        self.loss = loss
        self.loss_kwargs = loss_kwargs or {}
        self.trainer_config = trainer_config or TrainerConfig()
        self.batch_size = batch_size if batch_size is not None else Config.BATCH_SIZE
        self.device = device if device is not None else Config.DEVICE
        self.model: Optional[nn.Module] = None
        self.trainer: Optional[Trainer] = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from torch.utils.data import DataLoader
        if X_val is None or y_val is None:
            cut = max(1, int(len(X_train) * 0.85))
            X_val, y_val = X_train[cut:], y_train[cut:]
            X_train, y_train = X_train[:cut], y_train[:cut]
        train_ds = TabularDataset(X_train, y_train)
        val_ds = TabularDataset(X_val, y_val)
        pm = (self.device.type == 'cuda')
        common = dict(num_workers=0, pin_memory=pm)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, **common)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, **common)
        self.model = self.model_fn()
        self.trainer = Trainer(self.model, train_loader, val_loader,
                                loss=self.loss, loss_kwargs=self.loss_kwargs,
                                device=self.device, config=self.trainer_config)
        self.trainer.fit()
        return self

    def predict_proba(self, X):
        from torch.utils.data import DataLoader
        if self.trainer is None:
            raise RuntimeError(f'{self.name}: call fit before predict_proba.')
        y_dummy = np.zeros(len(X), dtype=np.int64)
        loader = DataLoader(TabularDataset(X, y_dummy),
                            batch_size=self.batch_size, shuffle=False)
        _, prob = self.trainer.predict(loader)
        return prob.astype(np.float32)


class TabNetEstimator(BaselineClassifier):
    """Wrap pytorch-tabnet's TabNetClassifier with the BaselineClassifier API.

    Auto-device adapter pattern: pass ``device_name='auto'`` so TabNet picks
    CUDA when available; ``try/except TypeError`` keeps the call compatible
    with older pytorch-tabnet versions that don't accept the kwarg.
    """

    def __init__(self, name: str = 'TabNet', *, device: str = 'auto', **kwargs):
        self.name = name
        self.device = device
        self.kwargs = kwargs
        self.estimator: Any = None

    def _resolve_device_name(self) -> str:
        if self.device != 'auto':
            return self.device
        return 'cuda' if torch.cuda.is_available() else 'cpu'

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError as e:
            raise ImportError(
                'pytorch-tabnet not installed; pip install pytorch-tabnet') from e
        # WAJIB float32 di sisi input — hemat VRAM vs default float64.
        X_train = np.asarray(X_train, dtype=np.float32)
        if X_val is not None:
            X_val = np.asarray(X_val, dtype=np.float32)
        params = dict(n_d=32, n_a=32, n_steps=4, gamma=1.3, lambda_sparse=1e-3,
                      optimizer_fn=torch.optim.Adam,
                      optimizer_params=dict(lr=2e-2), verbose=0)
        params.update(self.kwargs)
        try:
            self.estimator = TabNetClassifier(device_name=self._resolve_device_name(), **params)
        except TypeError:
            self.estimator = TabNetClassifier(**params)
        eval_set = [(X_val, y_val)] if X_val is not None else None
        # Silence pytorch-tabnet's informational early-stopping notice:
        #   "Best weights from best epoch are automatically used!"
        # It's expected behavior (we want best-epoch weights) and clutters CV logs.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Best weights from best epoch',
                                    category=UserWarning, module='pytorch_tabnet')
            self.estimator.fit(X_train, y_train, eval_set=eval_set,
                               eval_metric=['auc'], max_epochs=200,
                               patience=20, batch_size=256, virtual_batch_size=64)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        return self.estimator.predict_proba(X)[:, 1].astype(np.float32)


def build_baseline(name: str, n_features: int,
                   trainer_config: Optional[TrainerConfig] = None,
                   loss: str = 'focal',
                   loss_kwargs: Optional[dict] = None,
                   batch_size: int = 64,
                   device: Optional[torch.device] = None,
                   **model_kwargs) -> BaselineClassifier:
    """Build any baseline by name.

    Names: 'lr', 'rf', 'svm', 'xgboost', 'lightgbm', 'catboost', 'cnn',
    'lstm', 'cnn_lstm_attn', 'ft_transformer', 'tabnet', 'saint'.
    """
    key = name.lower().replace('-', '_')
    seed = 42

    if key == 'lr':
        from sklearn.linear_model import LogisticRegression
        return SklearnEstimator(
            LogisticRegression(max_iter=1000, random_state=seed, **model_kwargs),
            name='Logistic Regression')
    if key == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return SklearnEstimator(
            RandomForestClassifier(n_estimators=200, random_state=seed,
                                    n_jobs=-1, **model_kwargs),
            name='Random Forest')
    if key == 'svm':
        from sklearn.svm import SVC
        return SklearnEstimator(
            SVC(kernel='rbf', probability=True, random_state=seed, **model_kwargs),
            name='SVM-RBF')
    if key in ('xgboost', 'xgb'):
        return GradientBoostingEstimator('xgboost', name='XGBoost', random_state=seed, **model_kwargs)
    if key in ('lightgbm', 'lgbm'):
        return GradientBoostingEstimator('lightgbm', name='LightGBM', random_state=seed, **model_kwargs)
    if key in ('catboost', 'cb'):
        return GradientBoostingEstimator('catboost', name='CatBoost', random_state=seed, **model_kwargs)

    torch_kwargs = dict(loss=loss, loss_kwargs=loss_kwargs,
                        trainer_config=trainer_config,
                        batch_size=batch_size, device=device)

    if key == 'cnn':
        return TorchClassifier(lambda: CNNOnly(n_features, **model_kwargs),
                                name='CNN-only', **torch_kwargs)
    if key == 'lstm':
        return TorchClassifier(lambda: LSTMOnly(n_features, **model_kwargs),
                                name='LSTM-only', **torch_kwargs)
    if key in ('cnn_lstm_attn', 'cnnlstmbahdanau'):
        return TorchClassifier(lambda: CNNLSTMBahdanau(n_features, **model_kwargs),
                                name='CNN-LSTM+Bahdanau', **torch_kwargs)
    if key in ('ft_transformer', 'ft', 'fttransformer'):
        return TorchClassifier(lambda: FTTransformerPure(n_features, **model_kwargs),
                                name='FT-Transformer', **torch_kwargs)
    if key == 'saint':
        return TorchClassifier(lambda: SAINTLike(n_features, **model_kwargs),
                                name='SAINT-like', **torch_kwargs)
    if key == 'tabnet':
        return TabNetEstimator(name='TabNet', **model_kwargs)

    raise ValueError(f'unknown baseline {name!r}')


BASELINE_NAMES_CPU = ('lr', 'rf', 'svm', 'xgboost', 'lightgbm', 'catboost')
BASELINE_NAMES_TORCH = ('cnn', 'lstm', 'cnn_lstm_attn', 'ft_transformer', 'saint')
BASELINE_NAMES_OPTIONAL = ('tabnet',)
BASELINE_NAMES = BASELINE_NAMES_CPU + BASELINE_NAMES_TORCH + BASELINE_NAMES_OPTIONAL
