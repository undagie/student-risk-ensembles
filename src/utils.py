"""Reproducibility, device, and parameter-count utilities.

Device is owned by :mod:`src.config`. ``set_seed`` here is a thin compatibility
wrapper around :func:`config.seed_everything` so existing call sites keep
working.
"""
from __future__ import annotations

import torch

from .config import Config, seed_everything


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed RNGs. ``deterministic`` is honored for backward compatibility:
    when ``False`` we skip ``cudnn.deterministic`` (rarely needed; the notes
    recommend keeping determinism on for paper-grade reproducibility)."""
    seed_everything(seed)
    if not deterministic:
        torch.backends.cudnn.deterministic = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the single source-of-truth device (``Config.DEVICE``).

    ``prefer_cuda=False`` forces CPU for ad-hoc debugging without touching
    the global config.
    """
    if not prefer_cuda:
        return torch.device("cpu")
    return Config.DEVICE


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
