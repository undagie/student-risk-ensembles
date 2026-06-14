"""Probability calibration utilities for imbalanced binary classifiers.

Convention: ``y_prob`` is P(y=1) regardless of which class is "positive".
For this project the at-risk class is label 0 (minority, ~26%). Reliability
diagrams and ECE are scale-invariant to label flip, but cost-sensitive
threshold selection in :mod:`src.cost_sensitive` IS label-aware.

Two calibrators supported:
- Isotonic regression: non-parametric, more flexible, preferred for
  imbalanced + enough validation data (≥ 100 samples per class).
- Platt scaling: parametric (sigmoid), better when validation is tiny.
"""
from __future__ import annotations

from typing import Tuple, Union

import numpy as np

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


Calibrator = Union[IsotonicRegression, LogisticRegression]


def fit_isotonic(prob_uncal: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """Fit isotonic regression mapping raw prob -> calibrated prob."""
    ir = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    ir.fit(np.asarray(prob_uncal).ravel(), np.asarray(y).astype(int))
    return ir


def fit_platt(prob_uncal: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Fit sigmoid (Platt) calibration."""
    lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=500)
    lr.fit(np.asarray(prob_uncal).reshape(-1, 1), np.asarray(y).astype(int))
    return lr


def apply_calibrator(calibrator: Calibrator, prob_uncal: np.ndarray) -> np.ndarray:
    """Return calibrated probabilities in [0, 1]."""
    prob_uncal = np.asarray(prob_uncal).ravel()
    if isinstance(calibrator, IsotonicRegression):
        return np.clip(calibrator.transform(prob_uncal), 0.0, 1.0)
    # Platt
    return calibrator.predict_proba(prob_uncal.reshape(-1, 1))[:, 1]


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray,
                       n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-width binning reliability curve.

    Returns ``(mean_pred_per_bin, frac_positive_per_bin, bin_counts)``.
    NaN entries indicate empty bins.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges, right=False) - 1, 0, n_bins - 1)
    means_p, frac_pos, counts = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            means_p.append(np.nan); frac_pos.append(np.nan); counts.append(0)
        else:
            means_p.append(float(y_prob[mask].mean()))
            frac_pos.append(float(y_true[mask].mean()))
            counts.append(int(mask.sum()))
    return np.asarray(means_p), np.asarray(frac_pos), np.asarray(counts)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                                n_bins: int = 10) -> float:
    """ECE: weighted average of |mean_pred - frac_pos| across non-empty bins."""
    mp, fp, c = reliability_curve(y_true, y_prob, n_bins)
    total = c.sum()
    if total == 0:
        return float('nan')
    weights = c / total
    diffs = np.abs(mp - fp)
    return float(np.nansum(weights * diffs))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between probability and true label."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).ravel()
    return float(np.mean((y_true - y_prob) ** 2))


def calibration_report(y_true: np.ndarray, y_prob_uncal: np.ndarray,
                        y_prob_cal: np.ndarray, n_bins: int = 10) -> dict:
    """Side-by-side ECE + Brier before and after calibration."""
    return {
        'ECE_before': expected_calibration_error(y_true, y_prob_uncal, n_bins),
        'ECE_after':  expected_calibration_error(y_true, y_prob_cal,  n_bins),
        'Brier_before': brier_score(y_true, y_prob_uncal),
        'Brier_after':  brier_score(y_true, y_prob_cal),
    }
