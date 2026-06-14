"""Cost-sensitive threshold selection with FN:FP ratio sensitivity sweep.

The dataset uses label 0 for at-risk (minority) and label 1 for safe. The
"event of interest" is at-risk. The asymmetric costs are:

    cost_FN = cost of missing an at-risk student (failing to flag them)
    cost_FP = cost of a false alarm on a safe student

For EWS, cost_FN > cost_FP typically. We sweep the ratio
``r = cost_FN / cost_FP`` across ``{1, 2, 5, 10, 20}`` and report the
utility-optimal threshold and resulting confusion matrix at each ratio.

API note: ``y_prob`` is conventionally P(y=1) = P(safe). The optimal
"flag this student as at-risk" rule is therefore ``y_prob < threshold``,
i.e. when the safe-probability is LOW. To keep the rest of the codebase
consistent, the functions below internally translate to "at-risk score" =
``1 - y_prob`` and find the threshold that minimizes total cost.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import (
    balanced_accuracy_score, f1_score, matthews_corrcoef,
    precision_score, recall_score,
)


AT_RISK_LABEL = 0
SAFE_LABEL = 1


def _at_risk_predictions(y_prob_safe: np.ndarray, threshold: float) -> np.ndarray:
    """Predicted at-risk mask = safe-prob below threshold."""
    return (np.asarray(y_prob_safe).ravel() < threshold).astype(int)


def expected_cost(y_true: np.ndarray, y_prob_safe: np.ndarray,
                  threshold: float, cost_fn: float = 5.0,
                  cost_fp: float = 1.0) -> float:
    """Total cost under (FN, FP) where:
       FN = at-risk student NOT flagged   (predicted safe, actually at-risk)
       FP = safe   student     flagged   (predicted at-risk, actually safe)
    """
    y_true = np.asarray(y_true).astype(int)
    flagged_at_risk = _at_risk_predictions(y_prob_safe, threshold)
    actually_at_risk = (y_true == AT_RISK_LABEL).astype(int)
    fn = int(((actually_at_risk == 1) & (flagged_at_risk == 0)).sum())
    fp = int(((actually_at_risk == 0) & (flagged_at_risk == 1)).sum())
    return cost_fn * fn + cost_fp * fp


def find_min_cost_threshold(y_true: np.ndarray, y_prob_safe: np.ndarray,
                              cost_fn: float = 5.0, cost_fp: float = 1.0,
                              n_thresholds: int = 200) -> Tuple[float, float]:
    """Sweep thresholds; return ``(best_threshold, min_cost)``.

    The threshold applies to P(safe): flag at-risk when P(safe) < threshold.
    Higher threshold => more students flagged as at-risk.
    """
    thr_grid = np.linspace(0.005, 0.995, n_thresholds)
    costs = np.array([expected_cost(y_true, y_prob_safe, t, cost_fn, cost_fp)
                       for t in thr_grid])
    j = int(np.argmin(costs))
    return float(thr_grid[j]), float(costs[j])


def evaluate_at_threshold(y_true: np.ndarray, y_prob_safe: np.ndarray,
                            threshold: float) -> dict:
    """Confusion + at-risk-focused metrics at a given threshold.

    Reports ``Recall_at_risk``, ``Precision_at_risk``, ``F1_at_risk`` so the
    EWS-relevant numbers are unambiguous regardless of upstream sklearn defaults.
    """
    y_true = np.asarray(y_true).astype(int)
    flagged = _at_risk_predictions(y_prob_safe, threshold)
    actually_at_risk = (y_true == AT_RISK_LABEL).astype(int)
    tp = int(((actually_at_risk == 1) & (flagged == 1)).sum())  # at-risk caught
    fn = int(((actually_at_risk == 1) & (flagged == 0)).sum())  # at-risk missed
    fp = int(((actually_at_risk == 0) & (flagged == 1)).sum())  # false alarm
    tn = int(((actually_at_risk == 0) & (flagged == 0)).sum())  # safely cleared
    return {
        'threshold': threshold,
        'TP_at_risk_caught': tp,
        'FN_at_risk_missed': fn,
        'FP_false_alarm': fp,
        'TN_safe_cleared': tn,
        'Recall_at_risk':    recall_score(actually_at_risk, flagged, zero_division=0),
        'Precision_at_risk': precision_score(actually_at_risk, flagged, zero_division=0),
        'F1_at_risk':        f1_score(actually_at_risk, flagged, zero_division=0),
        'MCC':               matthews_corrcoef(actually_at_risk, flagged),
        'BalancedAcc':       balanced_accuracy_score(actually_at_risk, flagged),
    }


def sensitivity_sweep(y_true: np.ndarray, y_prob_safe: np.ndarray,
                       ratios: Iterable[float] = (1, 2, 5, 10, 20),
                       cost_fp: float = 1.0,
                       n_thresholds: int = 400) -> pd.DataFrame:
    """For each ``r`` in ``ratios``, find the threshold minimizing expected cost
    with ``cost_FN = r * cost_FP``, then report metrics at that threshold.

    Returns a long-form DataFrame with one row per ratio.
    """
    rows = []
    for r in ratios:
        cost_fn = float(r) * cost_fp
        thr, total_cost = find_min_cost_threshold(y_true, y_prob_safe,
                                                    cost_fn=cost_fn,
                                                    cost_fp=cost_fp,
                                                    n_thresholds=n_thresholds)
        metrics = evaluate_at_threshold(y_true, y_prob_safe, thr)
        metrics.update({
            'cost_ratio_FN_FP': float(r),
            'expected_total_cost': total_cost,
        })
        rows.append(metrics)
    df = pd.DataFrame(rows)
    cols = ['cost_ratio_FN_FP', 'threshold', 'expected_total_cost',
            'Recall_at_risk', 'Precision_at_risk', 'F1_at_risk',
            'MCC', 'BalancedAcc',
            'TP_at_risk_caught', 'FN_at_risk_missed',
            'FP_false_alarm', 'TN_safe_cleared']
    return df[cols]


def cost_curve(y_true: np.ndarray, y_prob_safe: np.ndarray,
                cost_fn: float, cost_fp: float = 1.0,
                n_thresholds: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(thresholds, costs)`` for plotting a cost-vs-threshold curve."""
    thr_grid = np.linspace(0.005, 0.995, n_thresholds)
    costs = np.array([expected_cost(y_true, y_prob_safe, t, cost_fn, cost_fp)
                       for t in thr_grid])
    return thr_grid, costs
