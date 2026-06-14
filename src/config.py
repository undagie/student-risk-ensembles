"""Single source of truth for GPU/CUDA setup and runtime hyperparameters.

Follows the conventions in ``../../GPU_CUDA_NOTES.md``:

- Pin ``CUDA_VISIBLE_DEVICES=0`` at import time unless the shell already sets it.
- Setup cuDNN once at startup (``cudnn.benchmark = True``) and clear cached
  allocator memory. Determinism is re-applied by :func:`seed_everything`.
- Expose ``Config.DEVICE`` as the ONLY place ``torch.device('cuda'/'cpu')``
  is constructed in this package. Every ``model.to(...)`` / ``tensor.to(...)``
  elsewhere must reference :data:`Config.DEVICE`.
- Allow OOM-friendly overrides via env vars: ``EXP1_BATCH_SIZE``,
  ``EXP1_MAX_LEN``, ``EXP1_SEED``.
"""
from __future__ import annotations

import os

import numpy as np
import torch


if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True


def _env_int(key: str, default: int) -> int:
    v = os.environ.get(key)
    try:
        return int(v) if v is not None else default
    except ValueError:
        return default


class Config:
    SEED       = _env_int("EXP1_SEED", 42)
    MAX_LEN    = _env_int("EXP1_MAX_LEN", 128)
    BATCH_SIZE = _env_int("EXP1_BATCH_SIZE", 64)
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print(f"[Experiment1] Device: {Config.DEVICE}")


def seed_everything(seed: int = Config.SEED) -> None:
    """Seed Python, NumPy, and PyTorch; enable cuDNN determinism."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def cuda_housekeeping() -> None:
    """Call between seeds/runs to drop fragmentation and sync the device."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
