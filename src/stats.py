"""Statistical tests for paired model comparison.

Implements McNemar's test for paired binary predictions, DeLong's test for
paired AUCs, Wilcoxon signed-rank for CV folds, multiple-comparison
corrections, and a bootstrap CI helper. Pairwise drivers turn dicts of
predictions into a square p-value matrix plus a long-form report ready to
paste into the paper.
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm, rankdata, wilcoxon


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                 continuity: bool = True) -> Dict[str, float]:
    """McNemar's chi-square test for paired classifier predictions."""
    y_true = np.asarray(y_true).ravel()
    pred_a = np.asarray(pred_a).ravel()
    pred_b = np.asarray(pred_b).ravel()
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(~correct_a & correct_b))
    c = int(np.sum(correct_a & ~correct_b))
    if b + c == 0:
        return {'b': b, 'c': c, 'chi2': 0.0, 'p_value': 1.0,
                'acc_a': float(correct_a.mean()), 'acc_b': float(correct_b.mean())}
    if continuity:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    else:
        chi2 = (b - c) ** 2 / (b + c)
    p = float(1.0 - chi2_dist.cdf(chi2, df=1))
    return {'b': b, 'c': c, 'chi2': float(chi2), 'p_value': p,
            'acc_a': float(correct_a.mean()), 'acc_b': float(correct_b.mean())}


def delong_aucs_and_cov(probs: np.ndarray, labels: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Compute AUCs and their covariance matrix via DeLong's structural method.

    `probs` has shape (K, N) for K predictors on the same N samples. Returns
    (auc_vector_K, cov_matrix_KxK). Based on Sun and Xu (2014).
    """
    labels = np.asarray(labels).astype(int).ravel()
    probs = np.atleast_2d(probs).astype(np.float64)
    K, N = probs.shape
    pos = labels == 1
    neg = labels == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m == 0 or n == 0:
        raise ValueError('Need both positive and negative samples for DeLong.')

    V10 = np.empty((K, m), dtype=np.float64)
    V01 = np.empty((K, n), dtype=np.float64)
    aucs = np.empty(K, dtype=np.float64)
    for k in range(K):
        p = probs[k]
        r_pos = rankdata(p[pos], method='average')
        r_neg = rankdata(p[neg], method='average')
        r_all = rankdata(p, method='average')
        V10[k] = (r_all[pos] - r_pos) / n
        V01[k] = 1.0 - (r_all[neg] - r_neg) / m
        aucs[k] = V10[k].mean()

    if K == 1:
        var = np.var(V10[0], ddof=1) / m + np.var(V01[0], ddof=1) / n
        cov = np.array([[var]])
    else:
        cov = np.cov(V10, ddof=1) / m + np.cov(V01, ddof=1) / n
    return aucs, cov


def delong_test(y_true: np.ndarray, y_prob_a: np.ndarray,
                y_prob_b: np.ndarray) -> Dict[str, float]:
    """Two-sided DeLong test for difference between two correlated AUCs."""
    probs = np.vstack([np.asarray(y_prob_a, dtype=np.float64),
                       np.asarray(y_prob_b, dtype=np.float64)])
    aucs, cov = delong_aucs_and_cov(probs, y_true)
    diff = aucs[0] - aucs[1]
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var_diff <= 0:
        return {'auc_a': float(aucs[0]), 'auc_b': float(aucs[1]),
                'auc_diff': float(diff), 'z': float('nan'), 'p_value': 1.0}
    z = diff / np.sqrt(var_diff)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {'auc_a': float(aucs[0]), 'auc_b': float(aucs[1]),
            'auc_diff': float(diff), 'z': float(z), 'p_value': p}


def wilcoxon_test(scores_a: Sequence[float], scores_b: Sequence[float],
                  alternative: str = 'two-sided') -> Dict[str, float]:
    """Wilcoxon signed-rank test for paired CV-fold scores."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if np.all(a == b):
        return {'statistic': 0.0, 'p_value': 1.0,
                'mean_a': float(a.mean()), 'mean_b': float(b.mean())}
    stat, p = wilcoxon(a, b, alternative=alternative, zero_method='wilcox')
    return {'statistic': float(stat), 'p_value': float(p),
            'mean_a': float(a.mean()), 'mean_b': float(b.mean())}


def adjust_p_values(p_values: Sequence[float],
                     method: str = 'bonferroni') -> np.ndarray:
    """Apply multiple-testing correction. Methods: bonferroni, holm, bh."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    method = method.lower()
    if method == 'bonferroni':
        return np.minimum(p * n, 1.0)
    if method == 'holm':
        order = np.argsort(p)
        adjusted = np.empty(n)
        prev = 0.0
        for rank, idx in enumerate(order):
            val = max((n - rank) * p[idx], prev)
            adjusted[idx] = min(val, 1.0)
            prev = adjusted[idx]
        return adjusted
    if method == 'bh':
        order = np.argsort(p)
        adjusted = np.empty(n)
        prev = 1.0
        for rank in range(n - 1, -1, -1):
            idx = order[rank]
            val = min(prev, p[idx] * n / (rank + 1))
            adjusted[idx] = val
            prev = val
        return np.minimum(adjusted, 1.0)
    raise ValueError(f'unknown correction method {method!r}')


def bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray,
                 metric_fn: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap percentile CI. Returns (point_estimate, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))
    scores = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            scores[i] = metric_fn(y_true[idx], y_score[idx])
        except Exception:
            scores[i] = np.nan
    lo = float(np.nanquantile(scores, alpha / 2))
    hi = float(np.nanquantile(scores, 1 - alpha / 2))
    return point, lo, hi


def pairwise_mcnemar(y_true: np.ndarray,
                      predictions: Mapping[str, np.ndarray],
                      correction: Optional[str] = 'bonferroni',
                      continuity: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """All-pairs McNemar test across models.

    Returns (p_matrix_DataFrame, long_form_results_DataFrame).
    """
    names = list(predictions.keys())
    n = len(names)
    p_mat = np.full((n, n), np.nan)
    rows = []
    for (i, a), (j, b) in combinations(enumerate(names), 2):
        res = mcnemar_test(y_true, predictions[a], predictions[b],
                            continuity=continuity)
        p_mat[i, j] = p_mat[j, i] = res['p_value']
        rows.append({'model_a': a, 'model_b': b, **res})
    long = pd.DataFrame(rows)
    if correction and len(long) > 0:
        long['p_adj'] = adjust_p_values(long['p_value'].values, method=correction)
    p_df = pd.DataFrame(p_mat, index=names, columns=names)
    return p_df, long


def pairwise_delong(y_true: np.ndarray,
                     probabilities: Mapping[str, np.ndarray],
                     correction: Optional[str] = 'bonferroni'
                     ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """All-pairs DeLong AUC comparison.

    Returns (p_matrix_DataFrame, long_form_results_DataFrame).
    """
    names = list(probabilities.keys())
    n = len(names)
    p_mat = np.full((n, n), np.nan)
    rows = []
    for (i, a), (j, b) in combinations(enumerate(names), 2):
        res = delong_test(y_true, probabilities[a], probabilities[b])
        p_mat[i, j] = p_mat[j, i] = res['p_value']
        rows.append({'model_a': a, 'model_b': b, **res})
    long = pd.DataFrame(rows)
    if correction and len(long) > 0:
        long['p_adj'] = adjust_p_values(long['p_value'].values, method=correction)
    p_df = pd.DataFrame(p_mat, index=names, columns=names)
    return p_df, long


def plot_significance_heatmap(p_matrix: pd.DataFrame,
                               alpha: float = 0.05,
                               title: Optional[str] = None,
                               save_to: Optional[str | Path] = None) -> Any:
    """Render a square p-value matrix with significance stars overlay."""
    import matplotlib.pyplot as plt
    from .viz import save_figure, significance_stars

    names = list(p_matrix.columns)
    n = len(names)
    M = p_matrix.values.astype(float).copy()
    display = np.where(np.isnan(M), 1.0, M)

    fig, ax = plt.subplots(figsize=(max(4, 0.45 * n + 2), max(3.5, 0.45 * n + 1.5)))
    im = ax.imshow(np.clip(display, 0, 1), cmap='Greys', vmin=0, vmax=1, aspect='equal')
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_yticklabels(names)

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, '-', ha='center', va='center', color='#777777', fontsize=9)
                continue
            p = M[i, j]
            if np.isnan(p):
                continue
            stars = significance_stars(p)
            color = 'white' if display[i, j] < 0.5 else 'black'
            label = stars if stars != 'ns' else f'{p:.2f}'
            ax.text(j, i, label, ha='center', va='center', color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('p-value')
    if title:
        ax.set_title(title)
    fig.tight_layout()
    if save_to is not None:
        save_figure(fig, save_to)
    return fig
