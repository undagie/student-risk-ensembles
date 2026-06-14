"""Hyperparameter optimization via Optuna TPE for tree-based base learners.

Each ``tune_*`` function takes (X, y) and returns ``(best_params, best_value, study)``
where ``best_value`` is the mean stratified-CV AUC-ROC at the best trial.

Note on label convention: this project labels at-risk as 0 and safe as 1.
AUC is rank-based and invariant to label flip, so we simply optimize AUC of
``predict_proba[:, 1]`` against ``y`` as-is.

Caveat on combining tree-internal class re-weighting with SMOTE-Tomek
====================================================================
The benchmark pipeline applies SMOTE-Tomek to each training fold before HPO.
Several tuners then also expose a class-re-weighting hyperparameter
(``class_weight`` for RF/LightGBM, ``auto_class_weights`` for CatBoost,
``scale_pos_weight`` for XGBoost). When TPE picks a non-null value, the model
is *doubly* imbalance-corrected: oversampled inputs AND re-weighted loss.

This usually leaves AUC (the search objective) unchanged or slightly higher,
because AUC is rank-based. But predicted probabilities shift toward the
minority class, hurting threshold-dependent metrics (MCC, F1, Brier).
Observed concretely for CatBoost: ``auto_class_weights='Balanced'`` was
selected, raising CV AUC by ~0.003 while dropping test-set MCC from
0.426 (untuned) to 0.354 (tuned). The main paper therefore reports the
untuned CatBoost in the headline table and keeps the tuned variant in the
appendix as an ablation. A future revision should either gate the
re-weighting hyperparameter off when SMOTE-Tomek is active, or use a
secondary objective like balanced-accuracy or MCC in the HPO loop.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple, Optional, TYPE_CHECKING

import numpy as np

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


if TYPE_CHECKING:  # pragma: no cover
    import optuna


def _require_optuna():
    """Lazy-import optuna so the rest of the package loads without it."""
    try:
        import optuna  # noqa: F401
        from optuna.samplers import TPESampler  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            'optuna required for src.hpo; pip install optuna>=3.5'
        ) from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna, TPESampler


def _cv_auc(estimator_factory: Callable, X: np.ndarray, y: np.ndarray,
            n_splits: int = 5, seed: int = 42, resample: bool = False) -> float:
    """Mean AUC across stratified folds. Fresh estimator per fold.

    Imbalance is handled by cost-sensitive class weighting inside each
    estimator's search space (``class_weight`` for RF/LightGBM,
    ``auto_class_weights`` for CatBoost, ``scale_pos_weight`` for XGBoost),
    NOT by resampling. The EDA showed the at-risk minority is spatially
    embedded in the majority (51% of at-risk points have <=1 same-class
    neighbour among their 5-NN), so SMOTE-family interpolation injects label
    noise and degrades the decision boundary; the imbalance ablation confirms
    cost weighting dominates every oversampling variant. ``resample`` is kept
    for backward compatibility but defaults to False.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, vl in skf.split(X, y):
        Xtr, ytr = X[tr], y[tr]
        if resample:
            from .data import smote_tomek_resample
            Xtr, ytr = smote_tomek_resample(Xtr, ytr, seed=seed)
        clf = estimator_factory()
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(X[vl])[:, 1]
        aucs.append(roc_auc_score(y[vl], prob))
    return float(np.mean(aucs))


def _run_study(objective: Callable, n_trials: int, seed: int):
    optuna, TPESampler = _require_optuna()
    study = optuna.create_study(direction='maximize',
                                sampler=TPESampler(seed=seed, multivariate=True))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value), study


def tune_rf(X, y, n_trials: int = 200, seed: int = 42,
            n_splits: int = 5) -> Tuple[Dict, float, object]:
    from sklearn.ensemble import RandomForestClassifier

    X = np.asarray(X); y = np.asarray(y).astype(int)

    def obj(trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 100, 1000, step=50),
            max_depth=trial.suggest_int('max_depth', 3, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 10),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            class_weight=trial.suggest_categorical('class_weight',
                                                    [None, 'balanced', 'balanced_subsample']),
            random_state=seed, n_jobs=-1,
        )
        return _cv_auc(lambda: RandomForestClassifier(**params), X, y,
                       n_splits=n_splits, seed=seed)

    return _run_study(obj, n_trials, seed)


def tune_catboost(X, y, n_trials: int = 200, seed: int = 42,
                  n_splits: int = 5) -> Tuple[Dict, float, object]:
    from catboost import CatBoostClassifier

    X = np.asarray(X); y = np.asarray(y).astype(int)

    def obj(trial) -> float:
        params = dict(
            iterations=trial.suggest_int('iterations', 100, 1000, step=50),
            depth=trial.suggest_int('depth', 4, 10),
            learning_rate=trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
            l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
            bagging_temperature=trial.suggest_float('bagging_temperature', 0.0, 1.0),
            border_count=trial.suggest_int('border_count', 32, 255),
            auto_class_weights=trial.suggest_categorical('auto_class_weights',
                                                          [None, 'Balanced', 'SqrtBalanced']),
            random_seed=seed, verbose=False, allow_writing_files=False,
        )
        return _cv_auc(lambda: CatBoostClassifier(**params), X, y,
                       n_splits=n_splits, seed=seed)

    return _run_study(obj, n_trials, seed)


def tune_xgboost(X, y, n_trials: int = 200, seed: int = 42,
                 n_splits: int = 5) -> Tuple[Dict, float, object]:
    from xgboost import XGBClassifier

    X = np.asarray(X); y = np.asarray(y).astype(int)

    def obj(trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 100, 1000, step=50),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            scale_pos_weight=trial.suggest_float('scale_pos_weight', 1.0, 5.0),
            tree_method='hist', random_state=seed, n_jobs=-1,
            eval_metric='auc', verbosity=0,
        )
        return _cv_auc(lambda: XGBClassifier(**params), X, y,
                       n_splits=n_splits, seed=seed)

    return _run_study(obj, n_trials, seed)


def tune_lightgbm(X, y, n_trials: int = 200, seed: int = 42,
                  n_splits: int = 5) -> Tuple[Dict, float, object]:
    from lightgbm import LGBMClassifier

    X = np.asarray(X); y = np.asarray(y).astype(int)

    def obj(trial) -> float:
        params = dict(
            n_estimators=trial.suggest_int('n_estimators', 100, 1000, step=50),
            num_leaves=trial.suggest_int('num_leaves', 8, 128),
            max_depth=trial.suggest_int('max_depth', -1, 12),
            learning_rate=trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            class_weight=trial.suggest_categorical('class_weight', [None, 'balanced']),
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        return _cv_auc(lambda: LGBMClassifier(**params), X, y,
                       n_splits=n_splits, seed=seed)

    return _run_study(obj, n_trials, seed)


TUNERS: Dict[str, Callable] = {
    'rf': tune_rf,
    'catboost': tune_catboost,
    'xgboost': tune_xgboost,
    'lightgbm': tune_lightgbm,
}


def build_tuned(name: str, params: Dict, seed: int = 42):
    """Construct an unfitted estimator from a tuned-params dict."""
    if name == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**params, random_state=seed, n_jobs=-1)
    if name == 'catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**params, random_seed=seed, verbose=False,
                                   allow_writing_files=False)
    if name == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(**params, random_state=seed, n_jobs=-1,
                              tree_method='hist', eval_metric='auc', verbosity=0)
    if name == 'lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params, random_state=seed, n_jobs=-1, verbose=-1)
    raise ValueError(f'unknown tuner name: {name}')
