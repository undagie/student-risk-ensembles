"""Calibrated stacking and tree ensembles for imbalanced at-risk SPP."""
from .config import Config, seed_everything, cuda_housekeeping
from .utils import set_seed, get_device, count_parameters
from .data import (
    Splits, TabularDataset, load_legacy_splits,
    stratified_split, minmax_fit_transform,
    smote_tomek_resample, make_loaders, class_weights_from_labels,
)
from .legacy_preprocess import (
    rebuild_splits_from_raw, build_d2_splits,
)
from .trainer import (
    Trainer, TrainerConfig, TrainingHistory,
    focal_loss, class_balanced_loss, make_loss,
    find_optimal_threshold, evaluate_binary,
)
from .baselines import (
    BaselineClassifier, SklearnEstimator, GradientBoostingEstimator,
    TorchClassifier, TabNetEstimator,
    CNNOnly, LSTMOnly, CNNLSTMBahdanau, FTTransformerPure, SAINTLike,
    build_baseline, BASELINE_NAMES, BASELINE_NAMES_CPU, BASELINE_NAMES_TORCH,
)
from .stats import (
    mcnemar_test, delong_test, delong_aucs_and_cov, wilcoxon_test,
    adjust_p_values, bootstrap_ci, pairwise_mcnemar, pairwise_delong,
    plot_significance_heatmap,
)
from .viz import (
    OKABE_ITO, PAUL_TOL_BRIGHT, setup_paper_style, save_figure, save_table,
    format_p_value, significance_stars, annotate_bars,
)
from .hpo import (
    tune_rf, tune_catboost, tune_xgboost, tune_lightgbm,
    TUNERS, build_tuned,
)
from .calibration import (
    fit_isotonic, fit_platt, apply_calibrator,
    reliability_curve, expected_calibration_error, brier_score,
    calibration_report,
)
from .stacking import CalibratedStackingClassifier
from .cost_sensitive import (
    AT_RISK_LABEL, SAFE_LABEL,
    expected_cost, find_min_cost_threshold, evaluate_at_threshold,
    sensitivity_sweep, cost_curve,
)

__all__ = [
    'Config', 'seed_everything', 'cuda_housekeeping',
    'set_seed', 'get_device', 'count_parameters',
    'Splits', 'TabularDataset', 'load_legacy_splits',
    'stratified_split', 'minmax_fit_transform',
    'smote_tomek_resample', 'make_loaders', 'class_weights_from_labels',
    'rebuild_splits_from_raw', 'build_d2_splits',
    'Trainer', 'TrainerConfig', 'TrainingHistory',
    'focal_loss', 'class_balanced_loss', 'make_loss',
    'find_optimal_threshold', 'evaluate_binary',
    'BaselineClassifier', 'SklearnEstimator', 'GradientBoostingEstimator',
    'TorchClassifier', 'TabNetEstimator',
    'CNNOnly', 'LSTMOnly', 'CNNLSTMBahdanau', 'FTTransformerPure', 'SAINTLike',
    'build_baseline', 'BASELINE_NAMES', 'BASELINE_NAMES_CPU', 'BASELINE_NAMES_TORCH',
    'mcnemar_test', 'delong_test', 'delong_aucs_and_cov', 'wilcoxon_test',
    'adjust_p_values', 'bootstrap_ci', 'pairwise_mcnemar', 'pairwise_delong',
    'plot_significance_heatmap',
    'OKABE_ITO', 'PAUL_TOL_BRIGHT', 'setup_paper_style', 'save_figure', 'save_table',
    'format_p_value', 'significance_stars', 'annotate_bars',
    'tune_rf', 'tune_catboost', 'tune_xgboost', 'tune_lightgbm',
    'TUNERS', 'build_tuned',
    'fit_isotonic', 'fit_platt', 'apply_calibrator',
    'reliability_curve', 'expected_calibration_error', 'brier_score',
    'calibration_report',
    'CalibratedStackingClassifier',
    'AT_RISK_LABEL', 'SAFE_LABEL',
    'expected_cost', 'find_min_cost_threshold', 'evaluate_at_threshold',
    'sensitivity_sweep', 'cost_curve',
]
__version__ = '0.1.0'
