"""Calibrated stacking ensemble for imbalanced binary classification.

Pipeline at fit time:
1. K-fold split the training set.
2. For each base learner, accumulate out-of-fold (OOF) ``predict_proba[:, 1]``
   across folds. Each fold trains a fresh clone.
3. Per base learner, fit an isotonic calibrator on its OOF predictions.
4. Apply each calibrator to its OOF column to get calibrated OOF.
5. Fit an LR meta-learner (``class_weight='balanced'``) on the calibrated OOF.
6. Refit each base learner on the *full* training set for test-time prediction.

At inference, each refit base produces a raw probability; its stored calibrator
maps that probability into the calibrated space; the meta-LR aggregates.

Design notes:
- The meta-learner sees calibrated probabilities, so its coefficients have a
  clean interpretation (relative trust per base learner).
- ``class_weight='balanced'`` in the meta keeps the imbalanced minority class
  influential. Imbalance at the base level is handled by each base's own
  cost-sensitive weighting (set during HPO), NOT by resampling: ``resample``
  defaults to False because the EDA showed the at-risk minority is spatially
  embedded in the majority, so SMOTE-family interpolation injects label noise.
- OOF generation is the canonical stacking pattern.
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .calibration import Calibrator, apply_calibrator, fit_isotonic


class CalibratedStackingClassifier(BaseEstimator, ClassifierMixin):
    """Stacking with per-base isotonic calibration on OOF predictions.

    Parameters
    ----------
    base_estimators : list of (name, estimator) tuples
        Unfitted estimators. Each is cloned per fold during OOF generation
        and once more for the full-data refit.
    meta_C : float, default 1.0
        Inverse regularization strength for the LR meta-learner.
    n_splits : int, default 5
        Inner CV folds for OOF generation.
    seed : int, default 42
        Reproducibility for the inner CV split.
    """

    def __init__(self, base_estimators: Iterable[Tuple[str, BaseEstimator]],
                 meta_C: float = 1.0, n_splits: int = 5, seed: int = 42,
                 resample: bool = False):
        self.base_estimators = list(base_estimators)
        self.meta_C = meta_C
        self.n_splits = n_splits
        self.seed = seed
        # When True, SMOTE-Tomek is applied within each OOF fold's training
        # partition only, so the out-of-fold probabilities that train the
        # calibrators and meta-learner keep the true class prevalence.
        self.resample = resample

    @property
    def name(self) -> str:
        return 'Calibrated Stacking'

    def fit(self, X, y, X_val=None, y_val=None):
        """Fit the ensemble. ``X_val/y_val`` accepted for API parity but unused
        (stacking uses internal CV)."""
        X = np.asarray(X)
        y = np.asarray(y).astype(int)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                               random_state=self.seed)
        n = len(y)
        K = len(self.base_estimators)
        oof = np.zeros((n, K), dtype=np.float64)

        # Step 1-2: out-of-fold base probabilities.
        for tr, vl in skf.split(X, y):
            Xtr, ytr = X[tr], y[tr]
            if self.resample:
                from .data import smote_tomek_resample
                Xtr, ytr = smote_tomek_resample(Xtr, ytr, seed=self.seed)
            for k, (_, est) in enumerate(self.base_estimators):
                e = clone(est)
                e.fit(Xtr, ytr)
                oof[vl, k] = e.predict_proba(X[vl])[:, 1]

        # Step 3-4: per-base isotonic calibration on OOF.
        self.calibrators_: List[Calibrator] = []
        oof_cal = np.zeros_like(oof)
        for k in range(K):
            cal = fit_isotonic(oof[:, k], y)
            self.calibrators_.append(cal)
            oof_cal[:, k] = apply_calibrator(cal, oof[:, k])

        # Step 5: meta-LR on calibrated OOF.
        self.meta_ = LogisticRegression(C=self.meta_C, solver='lbfgs',
                                          class_weight='balanced', max_iter=500)
        self.meta_.fit(oof_cal, y)

        # Step 6: refit bases on the full training set for test-time use.
        Xfull, yfull = X, y
        if self.resample:
            from .data import smote_tomek_resample
            Xfull, yfull = smote_tomek_resample(X, y, seed=self.seed)
        self.full_base_: List[Tuple[str, BaseEstimator]] = []
        for name, est in self.base_estimators:
            e = clone(est)
            e.fit(Xfull, yfull)
            self.full_base_.append((name, e))

        self.oof_calibrated_ = oof_cal
        self.oof_raw_ = oof
        self.y_ = y
        self.classes_ = np.array([0, 1])
        self.base_names_ = [name for name, _ in self.base_estimators]
        return self

    def _stack_proba(self, X) -> np.ndarray:
        X = np.asarray(X)
        K = len(self.full_base_)
        P = np.zeros((len(X), K))
        for k, (_, est) in enumerate(self.full_base_):
            P[:, k] = est.predict_proba(X)[:, 1]
            P[:, k] = apply_calibrator(self.calibrators_[k], P[:, k])
        return P

    def predict_proba(self, X) -> np.ndarray:
        Pcal = self._stack_proba(X)
        return self.meta_.predict_proba(Pcal)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def meta_weights(self) -> dict:
        """Return per-base meta-coefficient. Useful for paper diagnostics."""
        coefs = self.meta_.coef_.ravel()
        return {name: float(c) for name, c in zip(self.base_names_, coefs)}
