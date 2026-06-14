"""Build training splits from D2 (Mendeley dc3797vf3t) without TensorFlow.

The audit of the original recipe surfaced four problems with using D1
(Zenodo 16459132) or the D1+D2 merge:

1. The legacy D1 label rule ``FinalGrade >= 60`` mapped every D1 record to
   the failure class because FinalGrade is a 0-to-3 tier scale.
2. D1 and D2 measure different constructs (course-level grade vs cumulative
   probation or suspension), so a merged label conflates concepts.
3. Shared D1/D2 features have unit and concept mismatch (weekly vs daily
   study hours, 0-100 ExamScore vs 0-4 SGPA, smartphone vs internet, ...).
4. D1 has target leakage. FinalGrade is a deterministic binning of
   ExamScore (no record violates the tier boundaries), so any model with
   ExamScore as input achieves AUC = 1.0 and any model without it sits at
   AUC ~ 0.5. D1 is therefore unusable for architecture benchmarking.

This module trains exclusively on D2 with the at-risk early-warning label
(probation OR suspension == Yes becomes minority class 0). Logistic
regression and random forest baselines verify the signal is non-trivial
(LR AUC ~ 0.71, RF AUC ~ 0.80) with no single feature dominating, so
architecture comparisons are meaningful.
"""
from __future__ import annotations
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .data import Splits, smote_tomek_resample


D2_BINARY_COLS = [
    ('Gender', 'Male'),
    ('Do you have meritorious scholarship ?', 'Yes'),
    ('Do you use University transportation?', 'Yes'),
    ('What is your preferable learning mode?', 'Online'),
    ('Do you use smart phone?', 'Yes'),
    ('Do you have personal Computer?', 'Yes'),
    ('Do you attend in teacher consultancy for any kind of academical problems?', 'Yes'),
    ('Are you engaged with any co-curriculum activities?', 'Yes'),
    ('Do you have any health issues?', 'Yes'),
    ('Do you have any physical disabilities?', 'Yes'),
]

D2_NUMERIC_COLS = [
    'University Admission year', 'Age', 'H.S.C passing year',
    'Current Semester', 'How many hour do you study daily?',
    'How many times do you seat for study in a day?',
    'How many hour do you spent daily in social media?',
    'How many hour do you spent daily on your skill development?',
    'What was your previous SGPA?',
    'What is your current CGPA?',
    'How many Credit did you have completed?',
    'What is your monthly family income?',
]

D2_ORDINAL_COLS = [
    ('Status of your English language proficiency',
     {'Basic': 0, 'Intermediate': 1, 'Advanced': 2, 'Native': 3}),
]

# NOTE: 'Program' is intentionally excluded. The EDA showed it is constant
# across all 1,194 D2 records (single program), so it carries zero signal
# (point-biserial correlation undefined, single-feature AUC undefined). Keeping
# it would only add a dead column. The retained schema therefore has 27
# features, not 28.
D2_CATEGORICAL_COLS = [
    'What are the skills do you have ?',
    'What is you interested area?', 'What is your relationship status?',
    'With whom you are living with?',
]

D2_TARGET_COLS = ['Did you ever fall in probation?',
                   'Did you ever got suspension?']


def _yes(value) -> int:
    if pd.isna(value):
        return 0
    return 1 if str(value).strip().lower() in {'yes', 'y', 'true', '1', 'ya'} else 0


def _load_d2_raw(raw_dir: Path) -> pd.DataFrame:
    for name in ['Students_Performance_data_set.xlsx', 'dataset_d2.xlsx',
                  'dataset_d2.csv']:
        p = raw_dir / name
        if p.exists():
            return pd.read_excel(p) if p.suffix == '.xlsx' else pd.read_csv(p)
    raise FileNotFoundError(f'D2 file not found in {raw_dir}')


def _binarize_d2_at_risk(d2: pd.DataFrame) -> np.ndarray:
    prob = d2['Did you ever fall in probation?'].apply(_yes)
    susp = d2['Did you ever got suspension?'].apply(_yes)
    return ((prob == 0) & (susp == 0)).astype(np.int64).to_numpy()


def _encode_d2_features(d2: pd.DataFrame) -> Tuple[pd.DataFrame, list[str]]:
    """Encode D2 columns into a numeric feature frame plus the schema list."""
    out = pd.DataFrame(index=d2.index)
    feature_cols: list[str] = []

    for col, yes_value in D2_BINARY_COLS:
        if col not in d2.columns:
            continue
        out[col] = d2[col].apply(lambda v: 1 if str(v).strip().lower() ==
                                  yes_value.lower() else 0).astype(int)
        feature_cols.append(col)

    for col in D2_NUMERIC_COLS:
        if col not in d2.columns:
            continue
        clean = d2[col].astype(str).str.extract(r'(-?\d+(?:\.\d+)?)')[0]
        numeric = pd.to_numeric(clean, errors='coerce')
        out[col] = numeric.fillna(numeric.median()).astype(float)
        feature_cols.append(col)

    for col, mapping in D2_ORDINAL_COLS:
        if col not in d2.columns:
            continue
        encoded = d2[col].astype(str).str.strip().map(mapping)
        out[col] = encoded.fillna(0).astype(int)
        feature_cols.append(col)

    for col in D2_CATEGORICAL_COLS:
        if col not in d2.columns:
            continue
        cats = sorted(d2[col].dropna().astype(str).unique().tolist())
        mapping = {c: i for i, c in enumerate(cats)}
        out[col] = d2[col].astype(str).map(mapping).fillna(0).astype(int)
        feature_cols.append(col)

    out = out[feature_cols]
    return out, feature_cols


def build_d2_splits(raw_dir: str | Path,
                      out_pkl: str | Path,
                      val_size: float = 0.15,
                      test_size: float = 0.15,
                      seed: int = 42,
                      apply_resampling: bool = True,
                      verbose: bool = True) -> Tuple[Splits, MinMaxScaler, list[str]]:
    """Build train, val, test from D2 with the at-risk label.

    Label 0 means at-risk (probation or suspension Yes), label 1 means safe.
    About 26 percent of D2 are in the minority class, giving a legitimately
    imbalanced binary problem. Returns the Splits plus the fitted scaler
    plus the feature column order so external validation can match.
    """
    raw_dir = Path(raw_dir)
    out_pkl = Path(out_pkl)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)

    d2 = _load_d2_raw(raw_dir)
    if verbose:
        print(f'D2 loaded: {d2.shape}')

    y = _binarize_d2_at_risk(d2)
    X_df, feature_cols = _encode_d2_features(d2)
    X = X_df.to_numpy(dtype=float)
    if verbose:
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        print(f'features encoded: {len(feature_cols)}')
        print(f'labels: {n_pos:,} safe, {n_neg:,} at-risk '
               f'({n_neg/len(y)*100:.1f}% minority)')

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=val_size + test_size, stratify=y, random_state=seed)
    rel_test = test_size / (val_size + test_size)
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed)

    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_va = scaler.transform(X_va).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)

    if apply_resampling:
        X_tr, y_tr = smote_tomek_resample(X_tr, y_tr, seed=seed)
        if verbose:
            print(f'after SMOTE-Tomek train: {X_tr.shape}, '
                   f'minority ratio={(y_tr==0).mean():.3f}')

    splits = Splits(
        X_train=X_tr.astype(np.float32), y_train=y_tr.astype(np.int64),
        X_val=X_va.astype(np.float32), y_val=y_va.astype(np.int64),
        X_test=X_te.astype(np.float32), y_test=y_te.astype(np.int64),
        feature_cols=feature_cols,
    )

    with open(out_pkl, 'wb') as f:
        pickle.dump({
            'X_train': splits.X_train, 'y_train': splits.y_train,
            'X_val':   splits.X_val,   'y_val':   splits.y_val,
            'X_test':  splits.X_test,  'y_test':  splits.y_test,
            'feature_cols': splits.feature_cols,
            'label_semantics': 'd2_at_risk_probation_or_suspension',
            'source': 'D2_Mendeley_dc3797vf3t',
            'scaler_min': scaler.data_min_.tolist(),
            'scaler_max': scaler.data_max_.tolist(),
        }, f)
    if verbose:
        print(f'saved: {out_pkl}')
    return splits, scaler, feature_cols


def rebuild_splits_from_raw(raw_dir: str | Path, out_pkl: str | Path,
                              **kwargs) -> Splits:
    """Backward-compatible alias. Calls :func:`build_d2_splits`."""
    splits, _, _ = build_d2_splits(raw_dir, out_pkl, **kwargs)
    return splits


def build_d1_splits(*args, **kwargs):
    """Deprecated. D1 was found to be a synthetic dataset with target
    leakage (FinalGrade is a deterministic binning of ExamScore). Use
    :func:`build_d2_splits` instead."""
    raise NotImplementedError(
        'build_d1_splits has been removed because the D1 dataset has target '
        'leakage that makes every model trivially achieve AUC=1.0. Use '
        'build_d2_splits instead. See module docstring for the audit details.')


def align_d2_to_d1_schema(*args, **kwargs):
    """Deprecated. The D1+D2 merge is no longer supported."""
    raise NotImplementedError(
        'align_d2_to_d1_schema has been removed. D2 is the training dataset.')


D1_FEATURE_COLS: list[str] = []
