"""Data loading and preprocessing for Experiment 1.

The single entry point ``load_legacy_splits`` reuses the pickled D2 splits
produced by the TensorFlow KDD Tahap 2 notebook. ``TabularDataset`` and
``make_loaders`` wrap the resulting numpy arrays into PyTorch DataLoaders.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset


@dataclass
class Splits:
    """Train, val, and test arrays paired with feature names."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_cols: list[str]

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    def summary(self) -> str:
        def _stat(y):
            n1 = int((y == 1).sum())
            n0 = int((y == 0).sum())
            return f'{len(y):>6,} (1={n1:,} / 0={n0:,} | ratio={n1/max(n0,1):.2f}:1)'
        return (
            f'features: {self.n_features}  ({self.feature_cols[:4]}...)\n'
            f'train   : {_stat(self.y_train)}\n'
            f'val     : {_stat(self.y_val)}\n'
            f'test    : {_stat(self.y_test)}'
        )


def load_legacy_splits(splits_pkl_path: str | Path) -> Splits:
    """Load the splits.pkl produced by the legacy KDD Tahap 2 notebook."""
    import pickle
    p = Path(splits_pkl_path)
    if not p.exists():
        raise FileNotFoundError(
            f'splits.pkl not found at {p}. Run KDD_Pipeline_Tahap1_2.ipynb first '
            f'or pass the correct path.')
    with open(p, 'rb') as f:
        d = pickle.load(f)

    def _to_np(v):
        if hasattr(v, 'values'):
            return np.asarray(v.values, dtype=np.float32)
        return np.asarray(v, dtype=np.float32)

    return Splits(
        X_train=_to_np(d['X_train']),
        y_train=np.asarray(d['y_train']).astype(np.int64).ravel(),
        X_val=_to_np(d['X_val']),
        y_val=np.asarray(d['y_val']).astype(np.int64).ravel(),
        X_test=_to_np(d['X_test']),
        y_test=np.asarray(d['y_test']).astype(np.int64).ravel(),
        feature_cols=list(d['feature_cols']),
    )


def stratified_split(X: np.ndarray, y: np.ndarray,
                     val_size: float = 0.15, test_size: float = 0.15,
                     seed: int = 42) -> Splits:
    """Stratified 70/15/15 split when rebuilding from raw."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=val_size + test_size, stratify=y, random_state=seed)
    rel_test = test_size / (val_size + test_size)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed)
    return Splits(X_tr, y_tr, X_val, y_val, X_te, y_te, feature_cols=[])


def minmax_fit_transform(splits: Splits) -> Tuple[Splits, MinMaxScaler]:
    """Fit MinMaxScaler on train, apply to val and test."""
    sc = MinMaxScaler()
    Xtr = sc.fit_transform(splits.X_train).astype(np.float32)
    Xva = sc.transform(splits.X_val).astype(np.float32)
    Xte = sc.transform(splits.X_test).astype(np.float32)
    return Splits(Xtr, splits.y_train, Xva, splits.y_val, Xte, splits.y_test,
                  splits.feature_cols), sc


def smote_tomek_resample(X: np.ndarray, y: np.ndarray, seed: int = 42
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE plus Tomek Links to the training arrays only."""
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import TomekLinks
    smt = SMOTETomek(
        smote=SMOTE(sampling_strategy='auto', k_neighbors=5, random_state=seed),
        tomek=TomekLinks(sampling_strategy='majority'),
        random_state=seed)
    Xr, yr = smt.fit_resample(X, y)
    return Xr.astype(np.float32), np.asarray(yr).astype(np.int64)


class TabularDataset(Dataset):
    """Tensor dataset for tabular features and binary labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def make_loaders(splits: Splits, batch_size: Optional[int] = None,
                 num_workers: int = 0, pin_memory: Optional[bool] = None,
                 seed: Optional[int] = None
                 ) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, val, and test DataLoaders. Only train is shuffled.

    Defaults follow ``GPU_CUDA_NOTES.md``: ``batch_size`` from ``Config``,
    ``num_workers=0`` for Windows-safety, ``pin_memory`` auto-enabled iff CUDA
    is present, and a seeded ``Generator`` drives reproducible shuffling.
    """
    from .config import Config
    bs = batch_size if batch_size is not None else Config.BATCH_SIZE
    pm = pin_memory if pin_memory is not None else (Config.DEVICE.type == 'cuda')

    g = None
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)

    train_ds = TabularDataset(splits.X_train, splits.y_train)
    val_ds = TabularDataset(splits.X_val, splits.y_val)
    test_ds = TabularDataset(splits.X_test, splits.y_test)
    common = dict(num_workers=num_workers, pin_memory=pm)
    return (
        DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g, **common),
        DataLoader(val_ds, batch_size=bs, shuffle=False, **common),
        DataLoader(test_ds, batch_size=bs, shuffle=False, **common),
    )


def class_weights_from_labels(y: np.ndarray, scheme: str = 'inv_freq') -> torch.Tensor:
    """Per-class weights for binary labels.

    `inv_freq` returns N / (2 * n_c). `effective` returns the Cui et al. 2019
    weights with beta=0.9999.
    """
    y = np.asarray(y).ravel()
    n0 = max(int((y == 0).sum()), 1)
    n1 = max(int((y == 1).sum()), 1)
    if scheme == 'inv_freq':
        w0 = len(y) / (2.0 * n0)
        w1 = len(y) / (2.0 * n1)
    elif scheme == 'effective':
        beta = 0.9999
        w0 = (1 - beta) / (1 - beta ** n0)
        w1 = (1 - beta) / (1 - beta ** n1)
    else:
        raise ValueError(f'unknown scheme {scheme!r}')
    return torch.tensor([w0, w1], dtype=torch.float32)
