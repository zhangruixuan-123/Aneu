import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)



import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import json
import math
import platform
import re
import sys
import time
import traceback
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed, dump, load
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, ParameterGrid, ParameterSampler
from sklearn.svm import LinearSVR, SVR

try:
    import xgboost
    from xgboost import XGBRegressor
except ImportError as e:
    raise ImportError('Missing XGBoost. Run: pip install xgboost') from e

try:
    import lightgbm
    from lightgbm import LGBMRegressor
except ImportError as e:
    raise ImportError('Missing LightGBM. Run: pip install lightgbm') from e

warnings.filterwarnings("default", category=sklearn.exceptions.ConvergenceWarning)

RANDOM_STATE = 20260817
N_SPLITS = 5

N_JOBS = 4
PRE_DISPATCH = N_JOBS
PARALLEL_BACKEND = "threading"

RANDOM_SEARCH_N_ITER = 400
CONTINUE_ON_ERROR = True
ENCODING = "utf-8-sig"

ID_COL = "ID"
LABEL_COL = "coil_diameter(mm)"
SPEC_MATCH_ATOL = 1e-8
TIE_TOL = 1e-12
CLINICAL_TOLERANCE_MM = 1.0

ASYMMETRIC_SCENARIOS = (
    ("1_1", 1.0, 1.0),
    ("1_2", 1.0, 2.0),
    ("1_3", 1.0, 3.0),
    ("1_4", 1.0, 4.0),
)
CURRENT_SCENARIO = "1_1"
UNDERPREDICTION_COST_WEIGHT = 1.0
OVERPREDICTION_COST_WEIGHT = 1.0
TAU_SELECTION_PRIMARY_METRIC = "AsymmetricMAE"

BASE_CANDIDATE_CACHE = {}
FINAL_ESTIMATOR_CACHE = {}  

TAU_GRID = np.linspace(0.0, 1.0, 101)

N_BOOTSTRAP_CI = 5000
CI_CONFIDENCE_LEVEL = 0.95
CI_RANDOM_STATE = 20260903
SAVE_BOOTSTRAP_DISTRIBUTIONS = False

MAPPING_KEYS = ("Upward", "Nearest", "Downward", "LTP")

RAW_METRIC_KEYS = (
    "Raw_AsymmetricMAE", "Raw_MAE", "Raw_RMSE", "Raw_R2", "Raw_CCC",
)

MAPPED_METRIC_KEYS = (
    "AsymmetricMAE",
    "MAE",
    "RMSE",
    "R2",
    "CCC",
    "MedianAbsoluteError_mm",
    "MeanSignedError_mm",
    "UnderestimateRate_lt_0mm",
    "OverestimateRate_gt_0mm",
    "MeanUnderestimationMagnitude_mm",
    "MeanOverestimationMagnitude_mm",
    "Accuracy",
    "ExactMatchRate",
    "ClinicalApproxMatchRate_le_1mm",
    "ExactOrUndersizingAgreementRate_le_1mm",
    "MarkedUnderestimateRate_lt_minus1mm",
    "MarkedOverestimateRate_gt_plus1mm",
    "UnderestimationExcessMAE_gt_1mm",
    "OverestimationExcessMAE_gt_1mm",
    "SpecificationRankMAE",
    "QWK",
)

LABEL_PATH = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Train_Origin', 'Interal_Train_label.xlsx')
)

VAL_LABEL_PATH = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Val_Origin', 'Interal_Val_label.xlsx')
)

RESULT_BASE_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Result', 'Merge_MAE_Reg_\u03c4_Final_GPU')
)
RESULT_ROOT = RESULT_BASE_ROOT / CURRENT_SCENARIO

OUTPUT_ROOT = RESULT_ROOT / "Hyperparameter_Tuning_5Fold_Interal_train_Merge"

MODEL_ROOT = RESULT_ROOT / "Model_Merge"

VAL_OUTPUT_ROOT = RESULT_ROOT / "Interal_train_training_Val_Merge"
VAL_PRED_ROOT = VAL_OUTPUT_ROOT / "Predictions" / "Regression_11_models"

TRAIN_FEATURE_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Train', 'Origin', 'Merge_Final')
)

DATASETS = {
    "WholeROI-Rad_MaxROI-Rad": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_MaxROI-Morp": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_MaxROI-Morp.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_Clinical": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_Clinical.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_MaxROI-Morp_Clinical": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_MaxROI-Morp_Clinical.csv"
    ),
    "WholeROI-Rad_MaxROI-Morp": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Morp.csv"
    ),
    "WholeROI-Rad_MaxROI-Morp_Clinical": (
        TRAIN_FEATURE_ROOT / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Morp_Clinical.csv"
    ),
}

VAL_FEATURE_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Val', 'Origin', 'Merge_Final')
)

VAL_DATASETS = {
    "WholeROI-Rad_MaxROI-Rad": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_MaxROI-Morp": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_MaxROI-Morp.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_Clinical": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_Clinical.csv"
    ),
    "WholeROI-Rad_MaxROI-Rad_MaxROI-Morp_Clinical": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_MaxROI-Morp_Clinical.csv"
    ),
    "WholeROI-Rad_MaxROI-Morp": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Morp.csv"
    ),
    "WholeROI-Rad_MaxROI-Morp_Clinical": (
        VAL_FEATURE_ROOT / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Morp_Clinical.csv"
    ),
}

if set(DATASETS) != set(VAL_DATASETS):
    raise RuntimeError('Training and validation dataset keys differ.')

def safe_name(text: str) -> str:
    text = re.sub(r'[<>:"/\\|?*]+', "_", str(text))
    text = text.replace(" ", "_")
    return text.strip("._")


def json_safe(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def stable_seed(*parts) -> int:
    text = "||".join(map(str, parts))
    crc = zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF
    return int((RANDOM_STATE + crc) % (2**31 - 1))


def normalize_id(value):
    s = str(value).strip()
    if s.lower().endswith(".nii.gz"):
        s = s[:-7]
    elif s.lower().endswith(".nii"):
        s = s[:-4]
    return s.strip()


def atomic_write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding=ENCODING)
    os.replace(tmp, path)


def atomic_write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def resolve_column_by_stripped_name(columns, wanted):
    matches = [c for c in columns if str(c).strip() == wanted]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely match column '{wanted}'. Matches={matches}; all columns={list(columns)}"
        )
    return matches[0]


def concordance_correlation_coefficient(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean_true = float(np.mean(y_true))
    mean_pred = float(np.mean(y_pred))
    var_true = float(np.var(y_true, ddof=0))
    var_pred = float(np.var(y_pred, ddof=0))
    cov = float(np.mean((y_true - mean_true) * (y_pred - mean_pred)))
    denom = var_true + var_pred + (mean_true - mean_pred) ** 2
    if denom <= 0:
        return np.nan
    return float(2.0 * cov / denom)


def raw_regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "Raw_AsymmetricMAE": asymmetric_mae(y_true, y_pred),
        "Raw_MAE": float(mean_absolute_error(y_true, y_pred)),
        "Raw_RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "Raw_R2": float(r2_score(y_true, y_pred)),
        "Raw_CCC": float(concordance_correlation_coefficient(y_true, y_pred)),
    }


def build_spec_catalog(label_master):
    specs = np.sort(label_master[LABEL_COL].astype(float).unique())
    if len(specs) < 2:
        raise ValueError('coil_diameter(mm) requires at least two distinct sizes.')
    if not np.all(np.diff(specs) > 0):
        raise RuntimeError('Could not sort or deduplicate the specification list.')
    step = np.diff(specs)
    median_step = float(np.median(step))
    return specs.astype(float), median_step


def values_to_spec_indices(values, specs):
    values = np.asarray(values, dtype=float)
    specs = np.asarray(specs, dtype=float)
    distance = np.abs(values[:, None] - specs[None, :])
    idx = np.argmin(distance, axis=1)
    matched = np.isclose(values, specs[idx], rtol=0.0, atol=SPEC_MATCH_ATOL)
    if not np.all(matched):
        bad = values[~matched][:10]
        raise ValueError(
            f'Ground-truth labels contain values outside the allowed specification list; examples: {bad.tolist()}'
        )
    return idx.astype(int)


def nearest_projection(raw_pred, specs):
    
    raw_pred = np.asarray(raw_pred, dtype=float).ravel()
    specs = np.asarray(specs, dtype=float).ravel()
    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')
    dist = np.abs(raw_pred[:, None] - specs[None, :])
    idx = np.argmin(dist, axis=1).astype(int)
    return specs[idx].astype(float), idx


def downward_projection(raw_pred, specs):
    
    raw_pred = np.asarray(raw_pred, dtype=float).ravel()
    specs = np.asarray(specs, dtype=float).ravel()
    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')
    if len(specs) < 1 or not np.all(np.diff(specs) > 0):
        raise ValueError('specs must be a strictly increasing specification list.')
    idx = np.searchsorted(specs, raw_pred, side="right") - 1
    idx = np.clip(idx, 0, len(specs) - 1).astype(int)
    return specs[idx].astype(float), idx


def threshold_projection(raw_pred, specs, tau):
    
    raw_pred = np.asarray(raw_pred, dtype=float).ravel()
    specs = np.asarray(specs, dtype=float).ravel()
    tau = float(tau)

    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError('tau must be in [0,1].')
    if len(specs) < 1 or not np.all(np.diff(specs) > 0):
        raise ValueError('specs must be a strictly increasing specification list.')

    idx = np.empty(len(raw_pred), dtype=int)

    low_mask = raw_pred <= specs[0]
    high_mask = raw_pred >= specs[-1]
    mid_mask = ~(low_mask | high_mask)

    idx[low_mask] = 0
    idx[high_mask] = len(specs) - 1

    if np.any(mid_mask):
        z = raw_pred[mid_mask]
        upper_idx = np.searchsorted(specs, z, side="right")
        lower_idx = upper_idx - 1

        a = specs[lower_idx]
        b = specs[upper_idx]
        threshold = a + tau * (b - a)

        choose_upper = z > threshold
        idx[mid_mask] = np.where(choose_upper, upper_idx, lower_idx)

    return specs[idx].astype(float), idx.astype(int)


def run_projection_self_tests():
    specs = np.array([3.0, 4.0, 5.0, 6.0, 8.0], dtype=float)
    z = np.array([2.0, 3.0, 3.49, 3.50, 3.51, 5.72, 6.0, 7.9, 9.0])

    n_pred, n_idx = nearest_projection(z, specs)
    t05_pred, t05_idx = threshold_projection(z, specs, 0.5)
    if not np.array_equal(n_idx, t05_idx) or not np.allclose(n_pred, t05_pred):
        raise AssertionError('LTP(tau=0.5) must exactly match Nearest.')

    d_pred, d_idx = downward_projection(z, specs)
    t1_pred, t1_idx = threshold_projection(z, specs, 1.0)
    if not np.array_equal(d_idx, t1_idx) or not np.allclose(d_pred, t1_pred):
        raise AssertionError('LTP(tau=1) must exactly match Downward.')

    t0_pred, _ = threshold_projection(
        np.array([3.0, 3.01, 3.99, 4.0, 4.01, 7.99, 8.0]),
        specs,
        0.0,
    )
    expected = np.array([3.0, 4.0, 4.0, 4.0, 5.0, 8.0, 8.0])
    if not np.allclose(t0_pred, expected):
        raise AssertionError('LTP(tau=0) must exactly match Upward.')


def asymmetric_mae(y_true, y_pred, under_weight=None, over_weight=None):
    
    under_weight = UNDERPREDICTION_COST_WEIGHT if under_weight is None else float(under_weight)
    over_weight = OVERPREDICTION_COST_WEIGHT if over_weight is None else float(over_weight)
    if not (under_weight > 0 and over_weight > 0):
        raise ValueError('The underestimation and overestimation weights must both be positive.')
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.mean(under_weight * np.maximum(-err, 0.0)
                         + over_weight * np.maximum(err, 0.0)))


def mapped_metrics(y_true, y_pred_spec, specs):
    y_true = np.asarray(y_true, dtype=float)
    y_pred_spec = np.asarray(y_pred_spec, dtype=float)

    true_idx = values_to_spec_indices(y_true, specs)
    pred_idx = values_to_spec_indices(y_pred_spec, specs)

    signed_error = y_pred_spec - y_true
    abs_error = np.abs(signed_error)

    over_error = np.maximum(signed_error, 0.0)
    under_error = np.maximum(-signed_error, 0.0)
    over_mask = signed_error > SPEC_MATCH_ATOL
    under_mask = signed_error < -SPEC_MATCH_ATOL

    mean_over = float(np.mean(over_error[over_mask])) if np.any(over_mask) else 0.0
    mean_under = float(np.mean(under_error[under_mask])) if np.any(under_mask) else 0.0

    over_excess = np.maximum(signed_error - CLINICAL_TOLERANCE_MM, 0.0)
    under_excess = np.maximum(-signed_error - CLINICAL_TOLERANCE_MM, 0.0)

    qwk = cohen_kappa_score(true_idx, pred_idx, weights="quadratic")
    if not np.isfinite(qwk):
        qwk = -1.0

    return {
        "AsymmetricMAE": asymmetric_mae(y_true, y_pred_spec),
        "UnderpredictionCostWeight": float(UNDERPREDICTION_COST_WEIGHT),
        "OverpredictionCostWeight": float(OVERPREDICTION_COST_WEIGHT),
        "MAE": float(np.mean(abs_error)),
        "RMSE": float(math.sqrt(np.mean(np.square(signed_error)))),
        "R2": float(r2_score(y_true, y_pred_spec)),
        "CCC": float(concordance_correlation_coefficient(y_true, y_pred_spec)),
        "MedianAbsoluteError_mm": float(np.median(abs_error)),
        "MeanSignedError_mm": float(np.mean(signed_error)),
        "UnderestimateRate_lt_0mm": float(np.mean(under_mask)),
        "OverestimateRate_gt_0mm": float(np.mean(over_mask)),
        "MeanUnderestimationMagnitude_mm": mean_under,
        "MeanOverestimationMagnitude_mm": mean_over,
        "Accuracy": float(np.mean(abs_error <= SPEC_MATCH_ATOL)),
        "ExactMatchRate": float(np.mean(abs_error <= SPEC_MATCH_ATOL)),
        "ClinicalApproxMatchRate_le_1mm": float(
            np.mean(abs_error <= CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL)
        ),
        "ExactOrUndersizingAgreementRate_le_1mm": float(
            np.mean(
                (signed_error >= -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL)
                & (signed_error <= SPEC_MATCH_ATOL)
            )
        ),
        "MarkedUnderestimateRate_lt_minus1mm": float(
            np.mean(signed_error < -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL)
        ),
        "MarkedOverestimateRate_gt_plus1mm": float(
            np.mean(signed_error > CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL)
        ),
        "UnderestimationExcessMAE_gt_1mm": float(np.mean(under_excess)),
        "OverestimationExcessMAE_gt_1mm": float(np.mean(over_excess)),
        "SpecificationRankMAE": float(np.mean(np.abs(pred_idx - true_idx))),
        "QWK": float(qwk),
    }


def fold_metric_rows(y_true, raw_pred, mapped_pred, fold_assignment, specs):
    rows = []
    for fold in sorted(np.unique(fold_assignment)):
        mask = fold_assignment == fold
        row = {"fold": int(fold), "n": int(mask.sum())}
        row.update(raw_regression_metrics(y_true[mask], raw_pred[mask]))
        row.update(mapped_metrics(y_true[mask], mapped_pred[mask], specs))
        rows.append(row)
    return pd.DataFrame(rows)


def percentile_ci(values, confidence_level=CI_CONFIDENCE_LEVEL):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    alpha = 1.0 - float(confidence_level)
    lo, hi = np.percentile(values, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(lo), float(hi)


def make_paired_bootstrap_indices(n_samples, n_bootstrap=N_BOOTSTRAP_CI, seed=CI_RANDOM_STATE):
    
    if n_samples < 2:
        raise ValueError('Bootstrapping requires at least two patients.')
    rng = np.random.default_rng(int(seed))
    dtype = np.int32 if n_samples < np.iinfo(np.int32).max else np.int64
    return rng.integers(0, n_samples, size=(int(n_bootstrap), n_samples), dtype=dtype)


def _safe_r2_vectorized(yb, pb):
    resid_ss = np.sum((yb - pb) ** 2, axis=1)
    ymean = np.mean(yb, axis=1, keepdims=True)
    total_ss = np.sum((yb - ymean) ** 2, axis=1)
    out = np.full(len(yb), np.nan, dtype=float)
    ok = total_ss > TIE_TOL
    out[ok] = 1.0 - resid_ss[ok] / total_ss[ok]
    return out


def _ccc_vectorized(yb, pb):
    my = np.mean(yb, axis=1)
    mp = np.mean(pb, axis=1)
    vy = np.mean((yb - my[:, None]) ** 2, axis=1)
    vp = np.mean((pb - mp[:, None]) ** 2, axis=1)
    cov = np.mean((yb - my[:, None]) * (pb - mp[:, None]), axis=1)
    denom = vy + vp + (my - mp) ** 2
    out = np.full(len(yb), np.nan, dtype=float)
    ok = denom > TIE_TOL
    out[ok] = 2.0 * cov[ok] / denom[ok]
    return out


def bootstrap_raw_metric_distributions(y_true, raw_pred, bootstrap_indices):
    y_true = np.asarray(y_true, dtype=float)
    raw_pred = np.asarray(raw_pred, dtype=float)
    idx = np.asarray(bootstrap_indices)
    yb = y_true[idx]
    pb = raw_pred[idx]
    err = pb - yb
    return {
        "Raw_AsymmetricMAE": np.mean(
            UNDERPREDICTION_COST_WEIGHT * np.maximum(-err, 0.0)
            + OVERPREDICTION_COST_WEIGHT * np.maximum(err, 0.0), axis=1
        ),
        "Raw_MAE": np.mean(np.abs(err), axis=1),
        "Raw_RMSE": np.sqrt(np.mean(err ** 2, axis=1)),
        "Raw_R2": _safe_r2_vectorized(yb, pb),
        "Raw_CCC": _ccc_vectorized(yb, pb),
    }


def bootstrap_mapped_metric_distributions(y_true, mapped_pred, specs, bootstrap_indices):
    
    y_true = np.asarray(y_true, dtype=float)
    mapped_pred = np.asarray(mapped_pred, dtype=float)
    idx = np.asarray(bootstrap_indices)

    yb = y_true[idx]
    pb = mapped_pred[idx]
    err = pb - yb
    ae = np.abs(err)
    over = np.maximum(err, 0.0)
    under = np.maximum(-err, 0.0)
    over_mask = err > SPEC_MATCH_ATOL
    under_mask = err < -SPEC_MATCH_ATOL

    over_n = np.sum(over_mask, axis=1)
    under_n = np.sum(under_mask, axis=1)
    mean_over = np.divide(
        np.sum(over, axis=1), over_n,
        out=np.zeros(len(idx), dtype=float), where=over_n > 0,
    )
    mean_under = np.divide(
        np.sum(under, axis=1), under_n,
        out=np.zeros(len(idx), dtype=float), where=under_n > 0,
    )

    true_rank = values_to_spec_indices(y_true, specs)
    pred_rank = values_to_spec_indices(mapped_pred, specs)
    tr = true_rank[idx].astype(float)
    pr = pred_rank[idx].astype(float)
    rank_diff = pr - tr

    observed_rank_mse = np.mean(rank_diff ** 2, axis=1)
    mt = np.mean(tr, axis=1)
    mp = np.mean(pr, axis=1)
    expected_rank_mse = (
        np.mean(tr ** 2, axis=1)
        + np.mean(pr ** 2, axis=1)
        - 2.0 * mt * mp
    )
    qwk = np.full(len(idx), -1.0, dtype=float)
    ok = expected_rank_mse > TIE_TOL
    qwk[ok] = 1.0 - observed_rank_mse[ok] / expected_rank_mse[ok]

    exact = ae <= SPEC_MATCH_ATOL
    approx = ae <= CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL
    conservative = (
        (err >= -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL)
        & (err <= SPEC_MATCH_ATOL)
    )

    return {
        "AsymmetricMAE": np.mean(
            UNDERPREDICTION_COST_WEIGHT * under
            + OVERPREDICTION_COST_WEIGHT * over, axis=1
        ),
        "MAE": np.mean(ae, axis=1),
        "RMSE": np.sqrt(np.mean(err ** 2, axis=1)),
        "R2": _safe_r2_vectorized(yb, pb),
        "CCC": _ccc_vectorized(yb, pb),
        "MedianAbsoluteError_mm": np.median(ae, axis=1),
        "MeanSignedError_mm": np.mean(err, axis=1),
        "UnderestimateRate_lt_0mm": np.mean(under_mask, axis=1),
        "OverestimateRate_gt_0mm": np.mean(over_mask, axis=1),
        "MeanUnderestimationMagnitude_mm": mean_under,
        "MeanOverestimationMagnitude_mm": mean_over,
        "Accuracy": np.mean(exact, axis=1),
        "ExactMatchRate": np.mean(exact, axis=1),
        "ClinicalApproxMatchRate_le_1mm": np.mean(approx, axis=1),
        "ExactOrUndersizingAgreementRate_le_1mm": np.mean(conservative, axis=1),
        "MarkedUnderestimateRate_lt_minus1mm": np.mean(
            err < -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL, axis=1
        ),
        "MarkedOverestimateRate_gt_plus1mm": np.mean(
            err > CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL, axis=1
        ),
        "UnderestimationExcessMAE_gt_1mm": np.mean(
            np.maximum(-err - CLINICAL_TOLERANCE_MM, 0.0), axis=1
        ),
        "OverestimationExcessMAE_gt_1mm": np.mean(
            np.maximum(err - CLINICAL_TOLERANCE_MM, 0.0), axis=1
        ),
        "SpecificationRankMAE": np.mean(np.abs(rank_diff), axis=1),
        "QWK": qwk,
    }


def add_percentile_ci_fields(summary, distributions, confidence_level=CI_CONFIDENCE_LEVEL):
    for metric_name, values in distributions.items():
        lo, hi = percentile_ci(values, confidence_level)
        summary[f"{metric_name}_95CI_Lower"] = lo
        summary[f"{metric_name}_95CI_Upper"] = hi
        summary[f"{metric_name}_95CI"] = (
            f"{lo:.4f}-{hi:.4f}" if np.isfinite(lo) and np.isfinite(hi) else "NA"
        )
    return summary


def paired_mapping_difference_rows(
    dataset_name,
    model_key,
    model_name,
    point_metrics_by_mapping,
    bootstrap_distributions_by_mapping,
):
    
    pairs = [
        ("LTP", "Upward"),
        ("LTP", "Nearest"),
        ("LTP", "Downward"),
        ("Upward", "Nearest"),
        ("Upward", "Downward"),
        ("Nearest", "Downward"),
    ]
    rows = []
    for a, b in pairs:
        for metric in MAPPED_METRIC_KEYS:
            da = np.asarray(bootstrap_distributions_by_mapping[a][metric], dtype=float)
            db = np.asarray(bootstrap_distributions_by_mapping[b][metric], dtype=float)
            diff = da - db
            lo, hi = percentile_ci(diff)
            point = float(point_metrics_by_mapping[a][metric]) - float(point_metrics_by_mapping[b][metric])
            rows.append({
                "dataset": dataset_name,
                "model_key": model_key,
                "model": model_name,
                "mapping_A": a,
                "mapping_B": b,
                "metric": metric,
                "difference_A_minus_B": point,
                "difference_95CI_Lower": lo,
                "difference_95CI_Upper": hi,
                "difference_95CI": (
                    f"{lo:.4f}-{hi:.4f}" if np.isfinite(lo) and np.isfinite(hi) else "NA"
                ),
                "ci_excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
                "n_bootstrap": int(N_BOOTSTRAP_CI),
                "bootstrap_seed": int(CI_RANDOM_STATE),
            })
    return rows


def load_label_table(label_path: Path):
    if not label_path.exists():
        raise FileNotFoundError(f'Label file is missing: {label_path}')

    df = pd.read_excel(label_path)
    if df.shape[1] < 2:
        raise ValueError('Label file must contain ID and coil_diameter(mm).')

    id_source = resolve_column_by_stripped_name(df.columns, ID_COL)
    label_source = resolve_column_by_stripped_name(df.columns, LABEL_COL)

    out = df[[id_source, label_source]].copy()
    out.columns = [ID_COL, LABEL_COL]
    out[ID_COL] = out[ID_COL].astype(str).str.strip()
    out["_match_id"] = out[ID_COL].map(normalize_id)

    if out["_match_id"].eq("").any():
        raise ValueError('Label file contains empty IDs.')
    if out["_match_id"].duplicated().any():
        dup = out.loc[
            out["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()[:20]
        raise ValueError(f'Label file contains duplicate IDs; examples: {dup}')

    y = pd.to_numeric(out[LABEL_COL], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    if y.isna().any():
        bad = out.loc[y.isna(), ID_COL].tolist()[:20]
        raise ValueError(f'{LABEL_COL} contains missing, nonnumeric, or infinite values; example IDs: {bad}')
    if (y <= 0).any():
        raise ValueError('coil_diameter(mm) must be positive.')

    out[LABEL_COL] = y.astype(float)
    return out.reset_index(drop=True)


def load_feature_table(feature_path: Path, label_master: pd.DataFrame):
    if not feature_path.exists():
        raise FileNotFoundError(f'Feature file is missing: {feature_path}')

    feat = pd.read_csv(feature_path, low_memory=False)
    if feat.shape[1] < 2:
        raise ValueError(f'Feature file needs ID and at least one feature; shape={feat.shape}')
    if feat.columns.duplicated().any():
        dup = pd.Series(feat.columns[feat.columns.duplicated()]).unique().tolist()
        raise ValueError(f'Feature file contains duplicate column names; examples: {dup[:20]}')

    first_col = feat.columns[0]
    feat = feat.rename(columns={first_col: ID_COL}).copy()

    forbidden_norm = {LABEL_COL, "GradeDiameter"}  
    leaked = [c for c in feat.columns if str(c).strip() in forbidden_norm]
    if leaked:
        raise ValueError(f'Feature CSV contains label or outcome columns forbidden as inputs: {leaked}')

    feat[ID_COL] = feat[ID_COL].astype(str).str.strip()
    feat["_match_id"] = feat[ID_COL].map(normalize_id)
    if feat["_match_id"].eq("").any():
        raise ValueError(f'Feature file contains empty IDs: {feature_path}')
    if feat["_match_id"].duplicated().any():
        dup = feat.loc[
            feat["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()[:20]
        raise ValueError(f'Feature file contains duplicate IDs; examples: {dup}')

    feature_cols = [c for c in feat.columns if c not in {ID_COL, "_match_id"}]
    if not feature_cols:
        raise ValueError('No model features are present after ID.')

    feat[feature_cols] = feat[feature_cols].apply(pd.to_numeric, errors="coerce")
    values = feat[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad_count = int((~np.isfinite(values)).sum())
        bad_cols = feat[feature_cols].columns[
            ~np.isfinite(values).all(axis=0)
        ].tolist()
        raise ValueError(
            f'The feature table contains NaN or Inf; count: {bad_count} entries; example columns: {bad_cols[:20]}'
        )

    label_ids = set(label_master["_match_id"])
    feature_ids = set(feat["_match_id"])
    missing = sorted(label_ids - feature_ids)
    extra = sorted(feature_ids - label_ids)
    if missing or extra:
        raise ValueError(
            f'Label and feature ID sets differ. IDs in labels but not features={len(missing)}; extra feature IDs={len(extra)}； missing examples={missing[:5]}； extra examples={extra[:5]}'
        )

    merged = label_master[[ID_COL, "_match_id", LABEL_COL]].merge(
        feat.drop(columns=[ID_COL]),
        on="_match_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    X = merged[feature_cols].to_numpy(dtype=np.float64)
    y = merged[LABEL_COL].to_numpy(dtype=np.float64)
    ids = merged[ID_COL].to_numpy(dtype=str)

    stds = np.std(X, axis=0, ddof=0)
    zero_var_cols = [feature_cols[i] for i in np.where(stds == 0)[0]]
    if zero_var_cols:
        raise ValueError(
            f'Found {len(zero_var_cols)} zero-variance features; examples: {zero_var_cols[:20]}'
        )

    audit = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "missing_values": int(np.isnan(X).sum()),
        "infinite_values": int(np.isinf(X).sum()),
        "duplicate_ids": int(pd.Series(ids).duplicated().sum()),
        "target_min_mm": float(np.min(y)),
        "target_max_mm": float(np.max(y)),
        "target_unique_specs": int(len(np.unique(y))),
    }
    return X, y, ids, feature_cols, audit


def build_fixed_cv(label_master, specs):
    
    n = len(label_master)
    y_class = values_to_spec_indices(
        label_master[LABEL_COL].to_numpy(dtype=float),
        specs,
    )

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    dummy = np.zeros((n, 1), dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        splits = list(skf.split(dummy, y_class))
        split_warning_messages = [str(w.message) for w in caught]

    assignment = np.full(n, -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(splits, start=1):
        assignment[val_idx] = fold_idx

    if np.any(assignment < 1):
        raise RuntimeError('Could not generate exact-diameter stratified five-fold assignments.')

    fold_df = label_master[[ID_COL, LABEL_COL]].copy()
    fold_df["exact_spec_class"] = y_class
    fold_df["fold"] = assignment

    balance_rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        for class_idx, diameter_mm in enumerate(specs):
            balance_rows.append({
                "fold": int(fold_idx),
                "exact_spec_class": int(class_idx),
                "coil_diameter_mm": float(diameter_mm),
                "train_n": int(np.sum(y_class[train_idx] == class_idx)),
                "validation_n": int(np.sum(y_class[val_idx] == class_idx)),
            })

    balance_df = pd.DataFrame(balance_rows)
    return splits, assignment, fold_df, balance_df, split_warning_messages


@dataclass
class ModelSpec:
    key: str
    display_name: str
    family: str
    search_method: str
    space: dict
    random_iterations: int = RANDOM_SEARCH_N_ITER


def build_model_specs():
    specs = [
        ModelSpec(
            key="R01_Ridge",
            display_name="Ridge",
            family="Linear / regularized",
            search_method="grid",
            space={"alpha": np.logspace(-4, 4, 33).tolist()},
        ),
        ModelSpec(
            key="R02_Elastic_Net",
            display_name="Elastic Net",
            family="Linear / regularized",
            search_method="grid",
            space={
                "alpha": np.logspace(-4, 4, 33).tolist(),
                "l1_ratio": [0.1, 0.25, 0.5, 0.75, 0.9],
            },
        ),
        ModelSpec(
            key="R03_Huber",
            display_name="Huber",
            family="Robust linear",
            search_method="grid",
            space={
                "epsilon": [1.1, 1.35, 1.5, 1.75, 2.0],
                "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
            },
        ),
        ModelSpec(
            key="R04_Linear_SVR",
            display_name="Linear SVR",
            family="Kernel / margin",
            search_method="grid",
            space={
                "C": np.logspace(-6, 4, 41).tolist(),
                "epsilon": [0.0, 0.1, 0.25, 0.5, 1.0],
            },
        ),
        ModelSpec(
            key="R05_RBF_SVR",
            display_name="RBF-SVR",
            family="Kernel / margin",
            search_method="grid",
            space={
                "C":np.logspace(-6, 4, 41).tolist(),
                "gamma": (["scale", "auto"]+ np.logspace(-6, -1, 21).tolist()),
                "epsilon": [0.05, 0.1, 0.25, 0.5, 1.0],
            },
        ),
        ModelSpec(
            key="R06_Random_Forest",
            display_name="Random Forest",
            family="Tree ensemble",
            search_method="random",
            space={
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_split": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_leaf": [1, 2, 3, 4, 5, 6, 7, 8],
                "max_features": ["sqrt", "log2", 0.5, 0.8, 1.0],
                "bootstrap": [True, False],
            },
        ),
        ModelSpec(
            key="R07_Extra_Trees",
            display_name="Extra Trees",
            family="Tree ensemble",
            search_method="random",
            space={
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_split": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_leaf": [1, 2, 3, 4, 5, 6, 7, 8],
                "max_features": ["sqrt", "log2", 0.4,0.6, 0.8],
                "bootstrap": [False, True],
            },
        ),
        ModelSpec(
            key="R08_Gradient_Boosting",
            display_name="Gradient Boosting",
            family="Boosting",
            search_method="random",
            space={
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_split": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_leaf": [1, 2, 3, 4, 5, 6, 7, 8],
                "subsample": [0.7, 0.85, 1.0],
                "max_features": [None, "sqrt", 0.8],
                "loss": ["squared_error", "huber"],
            },
        ),
        ModelSpec(
            key="R09_XGBoost",
            display_name="XGBoost",
            family="Boosting",
            search_method="random",
            space={
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_child_weight": [1, 3, 5, 10],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "gamma": [0.0, 0.1, 0.5, 1.0],
                "reg_alpha": [0.0, 0.01, 0.1, 1.0],
                "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
            },
        ),
        ModelSpec(
            key="R10_LightGBM",
            display_name="LightGBM",
            family="Boosting",
            search_method="random",
            space={
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
                "num_leaves": [7, 15, 31, 63],
                "max_depth": [-1, 3, 5, 7, 9],
                "min_child_samples": [5, 10, 20, 30, 50, 80],
                "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
                "reg_alpha": [0.0, 0.001, 0.01, 0.1, 0.5, 1.0],
                "reg_lambda": [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
        ),
    ]

    if len(specs) != 10:
        raise RuntimeError(f'Expected 10 models; current={len(specs)}')
    return specs


def build_estimator(model_key, params, seed):
    params = dict(params)

    if model_key == "R01_Ridge":
        return Ridge(**params)

    if model_key == "R02_Elastic_Net":
        return ElasticNet(
            max_iter=100000,
            tol=1e-6,
            random_state=seed,
            **params,
        )

    if model_key == "R03_Huber":
        return HuberRegressor(
            max_iter=5000,
            tol=1e-6,
            **params,
        )

    if model_key == "R04_Linear_SVR":
        return LinearSVR(
            max_iter=500000,
            tol=1e-4,
            random_state=seed,
            **params,
        )

    if model_key == "R05_RBF_SVR":
        return SVR(
            kernel="rbf",
            cache_size=2048,
            **params,
        )

    if model_key == "R06_Random_Forest":
        return RandomForestRegressor(
            random_state=seed,
            n_jobs=1,
            criterion="squared_error",
            **params,
        )

    if model_key == "R07_Extra_Trees":
        return ExtraTreesRegressor(
            random_state=seed,
            n_jobs=1,
            criterion="squared_error",
            **params,
        )

    if model_key == "R08_Gradient_Boosting":
        return GradientBoostingRegressor(
            random_state=seed,
            **params,
        )

    if model_key == "R09_XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="mae",
            tree_method="hist",
            device="cuda",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
            **params,
        )

    if model_key == "R10_LightGBM":
        return LGBMRegressor(
            objective="regression",
            device_type="gpu",
            random_state=seed,
            n_jobs=1,
            subsample_freq=1,
            verbosity=-1,
            **params,
        )

    raise ValueError(f'Unknown model_key: {model_key}')


def count_grid_combinations(space):
    try:
        return len(list(ParameterGrid(space)))
    except Exception:
        return -1


def generate_candidates(spec: ModelSpec, dataset_name: str):
    if spec.search_method == "grid":
        candidates = list(ParameterGrid(spec.space))
    elif spec.search_method == "random":
        total = count_grid_combinations(spec.space)
        n_iter = spec.random_iterations
        if total >= 0:
            n_iter = min(n_iter, total)

        seed = stable_seed(
            "candidate_sampler",
            dataset_name,
            spec.key,
        )
        candidates = list(
            ParameterSampler(
                spec.space,
                n_iter=n_iter,
                random_state=seed,
            )
        )
    else:
        raise ValueError(
            f'{spec.key}: unknown search_method={spec.search_method}'
        )

    if not candidates:
        raise RuntimeError(f'{spec.key}: no candidate hyperparameters.')
    return candidates




def evaluate_base_candidate(
    candidate_index,
    model_key,
    params,
    X,
    y,
    cv_splits,
    dataset_name,
    specs,
):
    started = time.time()
    try:
        oof_raw = np.full(len(y), np.nan, dtype=float)
        fold_seconds = []

        for fold_idx, (train_idx, val_idx) in enumerate(cv_splits, start=1):
            seed = stable_seed(
                dataset_name, model_key, candidate_index, fold_idx
            )
            estimator = build_estimator(model_key, params, seed)

            fold_start = time.time()
            if model_key == "R04_Linear_SVR":
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "error", category=ConvergenceWarning
                    )
                    estimator.fit(X[train_idx], y[train_idx])
            else:
                estimator.fit(X[train_idx], y[train_idx])

            pred = np.asarray(
                estimator.predict(X[val_idx]), dtype=float
            ).ravel()
            if len(pred) != len(val_idx):
                raise RuntimeError('The predict() output length differs from the validation fold size.')
            oof_raw[val_idx] = pred
            fold_seconds.append(time.time() - fold_start)

        if not np.isfinite(oof_raw).all():
            raise RuntimeError('Out-of-fold regression predictions contain NaN or Inf.')

        raw_metrics = raw_regression_metrics(y, oof_raw)

        nearest_pred, _ = nearest_projection(oof_raw, specs)
        nearest_metrics = mapped_metrics(y, nearest_pred, specs)

        return {
            "candidate_index": int(candidate_index),
            "status": "SUCCESS",
            "params": dict(params),
            "params_json": json.dumps(
                json_safe(params), ensure_ascii=False, sort_keys=True
            ),
            "elapsed_seconds": float(time.time() - started),
            "mean_fold_fit_predict_seconds": float(np.mean(fold_seconds)),
            "oof_raw": oof_raw,
            **raw_metrics,
            "TieBreak_Nearest_ExactMatchRate": float(
                nearest_metrics["ExactMatchRate"]
            ),
            "TieBreak_Nearest_ClinicalApproxMatchRate_le_1mm": float(
                nearest_metrics["ClinicalApproxMatchRate_le_1mm"]
            ),
        }

    except Exception as exc:
        return {
            "candidate_index": int(candidate_index),
            "status": "FAIL",
            "params": dict(params),
            "params_json": json.dumps(
                json_safe(params), ensure_ascii=False, sort_keys=True
            ),
            "elapsed_seconds": float(time.time() - started),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "oof_raw": None,
        }


def base_candidate_sort_key(row):
    
    return (
        float(row["Raw_AsymmetricMAE"]),
        float(row["Raw_MAE"]),
        float(row["Raw_RMSE"]),
        -float(row["Raw_CCC"]) if np.isfinite(row["Raw_CCC"]) else np.inf,
        -float(row["Raw_R2"]) if np.isfinite(row["Raw_R2"]) else np.inf,
        -float(row.get("TieBreak_Nearest_ExactMatchRate", np.nan))
        if np.isfinite(row.get("TieBreak_Nearest_ExactMatchRate", np.nan)) else np.inf,
        -float(row.get("TieBreak_Nearest_ClinicalApproxMatchRate_le_1mm", np.nan))
        if np.isfinite(row.get("TieBreak_Nearest_ClinicalApproxMatchRate_le_1mm", np.nan)) else np.inf,
        int(row["candidate_index"]),
    )


def select_best_base_candidate(valid_rows):
    
    if not valid_rows:
        raise ValueError('No regression hyperparameter candidate succeeded.')
    minimum = min(float(row["Raw_AsymmetricMAE"]) for row in valid_rows)
    tied = [row for row in valid_rows
            if abs(float(row["Raw_AsymmetricMAE"]) - minimum) <= TIE_TOL]
    return min(tied, key=base_candidate_sort_key)



def evaluate_tau_grid(y_true, oof_raw, specs):
    rows = []
    pred_cache = {}

    for idx, tau in enumerate(TAU_GRID):
        tau = float(tau)
        pred, pred_idx = threshold_projection(oof_raw, specs, tau)
        metrics = mapped_metrics(y_true, pred, specs)

        rows.append({
            "tau_index": int(idx),
            "tau": tau,
            "threshold_fraction_between_adjacent_specs": tau,
            **metrics,
        })
        pred_cache[tau] = (pred, pred_idx)

    return rows, pred_cache


def select_tau(tau_rows):
    
    if not tau_rows:
        raise RuntimeError('tau_rows is empty.')
    minimum = min(float(r[TAU_SELECTION_PRIMARY_METRIC]) for r in tau_rows)
    eligible = [r for r in tau_rows
                if abs(float(r[TAU_SELECTION_PRIMARY_METRIC]) - minimum) <= TIE_TOL]
    best = max(eligible, key=lambda r: (float(r["tau"]), -int(r["tau_index"])))
    return best, {
        "objective": TAU_SELECTION_PRIMARY_METRIC,
        "minimum_AsymmetricMAE": float(minimum),
        "MAE_at_selected_tau": float(best["MAE"]),
        "n_tau_candidates_total": int(len(tau_rows)),
        "n_tau_candidates_tied_on_AsymmetricMAE": int(len(eligible)),
        "tie_rule": "larger tau",
        "underprediction_cost_weight": float(UNDERPREDICTION_COST_WEIGHT),
        "overprediction_cost_weight": float(OVERPREDICTION_COST_WEIGHT),
    }


MAPPING_CONFIG = {
    "Upward": {
        "folder": "Upward",
        "display_name": "Upward valid specification",
        "projection_method": "threshold_projection_tau_0",
        "fixed_tau": 0.0,
        "description": (
            "Threshold projection with tau=0. For a prediction strictly between "
            "adjacent valid specifications, choose the upper specification."
        ),
    },
    "Nearest": {
        "folder": "Nearest",
        "display_name": "Nearest valid specification",
        "projection_method": "threshold_projection_tau_0.5",
        "fixed_tau": 0.5,
        "description": (
            "Threshold projection with tau=0.5; equivalent to nearest valid "
            "specification, with exact threshold ties choosing the smaller specification."
        ),
    },
    "Downward": {
        "folder": "Downward",
        "display_name": "Downward valid specification",
        "projection_method": "threshold_projection_tau_1",
        "fixed_tau": 1.0,
        "description": (
            "Threshold projection with tau=1; equivalent to the largest valid "
            "specification not exceeding z."
        ),
    },
    "LTP": {
        "folder": "LTP",
        "display_name": "Learned threshold projection",
        "projection_method": "learned_threshold_projection",
        "fixed_tau": None,
        "description": (
            "For adjacent specifications a<b, use T_tau=a+tau*(b-a); choose b "
            "only when z>T_tau. Tau is selected from TAU_GRID using fixed 5-fold "
            "Train OOF predictions."
        ),
    },
}


def mapping_tau(mapping_key, selected_tau=None):
    if mapping_key not in MAPPING_CONFIG:
        raise ValueError(f'Unknown mapping_key: {mapping_key}')
    fixed_tau = MAPPING_CONFIG[mapping_key]["fixed_tau"]
    if fixed_tau is not None:
        return float(fixed_tau)
    if selected_tau is None:
        raise ValueError('LTP requires selected_tau.')
    return float(selected_tau)


def apply_mapping(mapping_key, raw_pred, specs, selected_tau=None):
    tau = mapping_tau(mapping_key, selected_tau)
    return threshold_projection(raw_pred, specs, tau)


def build_prediction_df(
    ids,
    fold_assignment,
    y,
    raw_pred,
    mapped_pred,
    mapped_idx,
    specs,
    mapping_key,
    selected_tau,
):
    true_idx = values_to_spec_indices(y, specs)
    signed_error = mapped_pred - y
    abs_error = np.abs(signed_error)

    return pd.DataFrame({
        ID_COL: ids,
        "fold": fold_assignment,
        "mapping": mapping_key,
        "projection_method": MAPPING_CONFIG[mapping_key]["projection_method"],
        "selected_tau": float(selected_tau),
        "asymmetric_cost_scenario": CURRENT_SCENARIO,
        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
        "true_coil_diameter_mm": y,
        "raw_continuous_prediction_mm": raw_pred,
        "projected_predicted_spec_mm": mapped_pred,
        "true_spec_rank": true_idx,
        "predicted_spec_rank": mapped_idx,
        "signed_error_mm": signed_error,
        "absolute_error_mm": abs_error,
        "exact_match": abs_error <= SPEC_MATCH_ATOL,
        "clinical_approx_match_le_1mm": (
            abs_error <= CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL
        ),
        "exact_or_undersizing_agreement_le_1mm": (
            (signed_error >= -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL)
            & (signed_error <= SPEC_MATCH_ATOL)
        ),
        "marked_underestimate_lt_minus1mm": (
            signed_error < -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL
        ),
        "marked_overestimate_gt_plus1mm": (
            signed_error > CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL
        ),
        "underestimate_any": signed_error < -SPEC_MATCH_ATOL,
        "overestimate_any": signed_error > SPEC_MATCH_ATOL,
        "underestimation_excess_gt_1mm": np.maximum(
            -signed_error - CLINICAL_TOLERANCE_MM, 0.0
        ),
        "overestimation_excess_gt_1mm": np.maximum(
            signed_error - CLINICAL_TOLERANCE_MM, 0.0
        ),
    })


def model_mapping_rank(df):
    
    if df.empty:
        return df.copy()
    out = []
    for (dataset, mapping), g in df.groupby(["dataset", "mapping"], sort=False):
        g = g.copy().sort_values(
            ["AsymmetricMAE", "MAE", "RMSE", "CCC", "R2", "Accuracy", "Raw_MAE", "model_key"],
            ascending=[True, True, True, False, False, False, True, True],
        ).reset_index(drop=True)
        g["rank_by_mapped_AsymmetricMAE"] = np.arange(1, len(g) + 1)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def build_path_check_df():
    rows = [
        {
            "type": "train_label",
            "name": "Internal_Train_label",
            "path": str(LABEL_PATH),
            "exists": LABEL_PATH.exists(),
        },
        {
            "type": "val_label_final_evaluation_only",
            "name": "Internal_Val_label",
            "path": str(VAL_LABEL_PATH),
            "exists": VAL_LABEL_PATH.exists(),
        },
    ]
    for name, path in DATASETS.items():
        rows.append({
            "type": "train_feature",
            "name": name,
            "path": str(path),
            "exists": path.exists(),
        })
    for name, path in VAL_DATASETS.items():
        rows.append({
            "type": "val_feature",
            "name": name,
            "path": str(path),
            "exists": path.exists(),
        })
    return pd.DataFrame(rows)


def save_environment_info(output_root):
    rows = [
        {"package": "python", "version": sys.version.replace("\n", " ")},
        {"package": "platform", "version": platform.platform()},
        {"package": "numpy", "version": np.__version__},
        {"package": "pandas", "version": pd.__version__},
        {"package": "scipy", "version": scipy.__version__},
        {"package": "scikit-learn", "version": sklearn.__version__},
        {"package": "xgboost", "version": xgboost.__version__},
        {"package": "lightgbm", "version": lightgbm.__version__},
        {"package": "random_state", "version": RANDOM_STATE},
        {"package": "n_jobs", "version": N_JOBS},
        {"package": "parallel_backend", "version": PARALLEL_BACKEND},
    ]
    atomic_write_csv(pd.DataFrame(rows), output_root / "00_environment_versions.csv")


def save_global_protocol(output_root, specs, median_step, model_specs):
    tau_table = pd.DataFrame([
        {
            "tau": float(tau),
            "decision_boundary_fraction": float(tau),
            "interpretation": (
                "Upward endpoint" if np.isclose(tau, 0.0)
                else "Nearest endpoint" if np.isclose(tau, 0.5)
                else "Downward endpoint" if np.isclose(tau, 1.0)
                else "learned-threshold candidate"
            ),
        }
        for tau in TAU_GRID
    ])
    atomic_write_csv(tau_table, output_root / "00_LTP_tau_grid.csv")

    mappings = pd.DataFrame([
        {
            "mapping": key,
            "folder": cfg["folder"],
            "display_name": cfg["display_name"],
            "projection_method": cfg["projection_method"],
            "description": cfg["description"],
        }
        for key, cfg in MAPPING_CONFIG.items()
    ])
    atomic_write_csv(mappings, output_root / "00_four_mapping_protocol.csv")

    model_catalog = pd.DataFrame([
        {
            "model_key": s.key,
            "model": s.display_name,
            "family": s.family,
            "search_method": s.search_method,
            "finite_grid_combinations": count_grid_combinations(s.space),
            "actual_candidate_budget": (
                count_grid_combinations(s.space)
                if s.search_method == "grid"
                else min(RANDOM_SEARCH_N_ITER, count_grid_combinations(s.space))
            ),
            "search_space_json": json.dumps(
                json_safe(s.space), ensure_ascii=False, sort_keys=True
            ),
        }
        for s in model_specs
    ])
    atomic_write_csv(model_catalog, output_root / "00_model_catalog_and_search_spaces.csv")

    protocol = {
        "study_outcome": LABEL_COL,
        "development_cohort": "Internal Train only",
        "cv": f"fixed shuffled {N_SPLITS}-fold StratifiedKFold on Train-derived exact-spec classes",
        "base_hyperparameter_selection": (
            "minimize scenario-weighted continuous OOF Raw_AsymmetricMAE (weights w_under:w_over); ties use Raw_MAE, Raw_RMSE, higher Raw_CCC, higher Raw_R2, Nearest exact and <=1mm match rate"
        ),
        "mappings": list(MAPPING_KEYS),
        "ltp_formula": "T_tau(a,b)=a+tau*(b-a); choose b if z>T_tau else a",
        "tau_grid": TAU_GRID.tolist(),
        "tau_selection": "minimum pooled OOF mapped AsymmetricMAE; exact cost tie -> larger tau",
        "tau_selection_primary_metric": TAU_SELECTION_PRIMARY_METRIC,
        "asymmetric_cost_scenario": CURRENT_SCENARIO,
        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
        "asymmetric_mae_formula": "mean(w_under*max(true-pred,0) + w_over*max(pred-true,0))",
        "base_regressor_selection_unaffected_by_cost_scenario": False,
        "base_regressor_selection_primary_metric": "Raw_AsymmetricMAE",
        "scenario_shared_candidate_OOF_computation": True,
        "scenario_specific_best_hyperparameters": True,
        "scenario_specific_final_fit_if_hyperparameters_differ": True,
        "bootstrap": (
            f"{N_BOOTSTRAP_CI} patient-level paired bootstrap resamples; percentile "
            f"{CI_CONFIDENCE_LEVEL:.0%} CI; bootstrap seed={CI_RANDOM_STATE}; same "
            "resampling indices for Upward, Nearest, Downward and LTP"
        ),
        "clinical_tolerance_mm": CLINICAL_TOLERANCE_MM,
        "removed_from_main_analysis": [
            "Ordinal_only",
            "Ordinal_Safety_full",
            "CompositeLoss",
        ],
        "specification_catalog": specs.tolist(),
        "median_spec_step_mm": median_step,
        "development_only_warning": (
            "Upstream feature selection used full Internal Train; OOF metrics are "
            "development/tuning metrics and must not be reported as unbiased final performance."
        ),
    }
    atomic_write_json(protocol, output_root / "00_analysis_protocol.json")


def atomic_write_npy(array, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(array), allow_pickle=False)
    os.replace(tmp, path)


def load_validation_feature_only(val_path: Path, train_feature_cols, train_ids=None):
    
    if not val_path.exists():
        raise FileNotFoundError(f'Validation feature file is missing: {val_path}')

    feat = pd.read_csv(val_path, low_memory=False)
    if feat.shape[1] < 2:
        raise ValueError(
            f'Validation feature file needs ID and at least one feature; shape={feat.shape}: {val_path}'
        )
    if feat.columns.duplicated().any():
        dup = pd.Series(feat.columns[feat.columns.duplicated()]).unique().tolist()
        raise ValueError(f'Validation feature file contains duplicate column names; examples: {dup[:20]}')

    first_col = feat.columns[0]
    feat = feat.rename(columns={first_col: ID_COL}).copy()

    forbidden_cols = {LABEL_COL, "GradeDiameter"}  
    leaked = [c for c in feat.columns if str(c).strip() in forbidden_cols]
    if leaked:
        raise ValueError(f'Validation CSV contains label or outcome columns forbidden as model inputs: {leaked}')

    feat[ID_COL] = feat[ID_COL].astype(str).str.strip()
    feat["_match_id"] = feat[ID_COL].map(normalize_id)
    if feat["_match_id"].eq("").any():
        raise ValueError(f'Validation feature file contains empty IDs: {val_path}')
    if feat["_match_id"].duplicated().any():
        dup = feat.loc[
            feat["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()[:20]
        raise ValueError(f'Validation feature file contains duplicate IDs; examples: {dup}')

    train_feature_cols = list(train_feature_cols)
    val_feature_cols = [c for c in feat.columns if c not in {ID_COL, "_match_id"}]
    missing_features = sorted(set(train_feature_cols) - set(val_feature_cols))
    extra_features = sorted(set(val_feature_cols) - set(train_feature_cols))
    if missing_features or extra_features or len(val_feature_cols) != len(train_feature_cols):
        raise ValueError(
            f'Validation and training feature sets differ. Training p={len(train_feature_cols)}, Val p={len(val_feature_cols)}; missing={missing_features[:20]}; extra={extra_features[:20]}; file={val_path}'
        )

    feat[train_feature_cols] = feat[train_feature_cols].apply(pd.to_numeric, errors="coerce")
    X_val = feat[train_feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(X_val).all():
        bad_count = int((~np.isfinite(X_val)).sum())
        raise ValueError(f'Validation features contain NaN or Inf; count: {bad_count} entries.')

    ids = feat[ID_COL].to_numpy(dtype=str)
    match_ids = feat["_match_id"].to_numpy(dtype=str)

    overlap_n = 0
    if train_ids is not None:
        train_match = {normalize_id(x) for x in np.asarray(train_ids, dtype=str)}
        overlap_n = len(train_match.intersection(set(match_ids)))
        if overlap_n:
            raise ValueError(f'Training and validation contain {overlap_n} duplicate IDs violate the independent validation requirement.')

    audit = {
        "n_val": int(len(ids)),
        "n_features": int(len(train_feature_cols)),
        "feature_names_match_train": True,
        "feature_order_for_prediction": "Train feature order",
        "train_val_id_overlap": int(overlap_n),
        "Val_labels_loaded_here": False,
    }
    return X_val, ids, match_ids, audit


def load_validation_labels_with_train_specs(val_label_path: Path, specs):
    
    if not val_label_path.exists():
        raise FileNotFoundError(f'Validation label file is missing: {val_label_path}')

    df = pd.read_excel(val_label_path)
    if df.shape[1] < 2:
        raise ValueError('Validation label file must contain ID and coil_diameter(mm).')

    id_source = resolve_column_by_stripped_name(df.columns, ID_COL)
    label_source = resolve_column_by_stripped_name(df.columns, LABEL_COL)
    out = df[[id_source, label_source]].copy()
    out.columns = [ID_COL, LABEL_COL]
    out[ID_COL] = out[ID_COL].astype(str).str.strip()
    out["_match_id"] = out[ID_COL].map(normalize_id)

    if out["_match_id"].eq("").any():
        raise ValueError('Validation label file contains empty IDs.')
    if out["_match_id"].duplicated().any():
        dup = out.loc[
            out["_match_id"].duplicated(keep=False), "_match_id"
        ].tolist()[:20]
        raise ValueError(f'Validation label file contains duplicate IDs; examples: {dup}')

    y = pd.to_numeric(out[LABEL_COL], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if y.isna().any():
        bad = out.loc[y.isna(), ID_COL].tolist()[:20]
        raise ValueError(f'Val {LABEL_COL} contains missing, nonnumeric, or infinite values; example IDs: {bad}')
    out[LABEL_COL] = y.astype(float)

    specs = np.asarray(specs, dtype=float)
    unseen = [
        float(v) for v in np.sort(out[LABEL_COL].unique())
        if not np.any(np.isclose(specs, float(v), atol=SPEC_MATCH_ATOL, rtol=0.0))
    ]
    if unseen:
        raise ValueError(
            'Validation contains diameters absent from the training specification list: '
            + ", ".join(f"{v:g}" for v in unseen)
        )

    out["true_spec_rank"] = values_to_spec_indices(
        out[LABEL_COL].to_numpy(dtype=float), specs
    )
    return out.reset_index(drop=True)


def save_final_model_artifacts(
    estimator,
    dataset_name,
    model_spec,
    feature_cols,
    best_params,
    selected_tau,
    specs,
    fit_seed,
    train_feature_path,
    val_feature_path,
):
    
    model_dir = MODEL_ROOT / safe_name(dataset_name) / safe_name(model_spec.key)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "final_regression_model.joblib"
    dump(estimator, model_path, compress=3)

    feature_df = pd.DataFrame({
        "feature_index": np.arange(len(feature_cols), dtype=int),
        "feature_name": list(feature_cols),
    })
    atomic_write_csv(feature_df, model_dir / "feature_names_in_model_order.csv")

    spec_df = pd.DataFrame({
        "spec_rank": np.arange(len(specs), dtype=int),
        "coil_diameter_mm": np.asarray(specs, dtype=float),
    })
    atomic_write_csv(spec_df, model_dir / "Train_fixed_coil_specification_mapping.csv")

    metadata = {
        "dataset": dataset_name,
        "model_key": model_spec.key,
        "model": model_spec.display_name,
        "family": model_spec.family,
        "training_mode": "FULL_TRAIN_SINGLE_FIT_AFTER_5FOLD_TUNING",
        "n_features": int(len(feature_cols)),
        "feature_names": list(feature_cols),
        "best_params": dict(best_params),
        "selected_LTP_tau": float(selected_tau),
        "fit_seed": int(fit_seed),
        "Train_fixed_specification_catalog_mm": np.asarray(specs, dtype=float).tolist(),
        "train_feature_file": str(train_feature_path),
        "val_feature_file": str(val_feature_path),
        "train_label_file": str(LABEL_PATH),
        "val_label_file": str(VAL_LABEL_PATH),
        "Val_used_for_training": False,
        "Val_label_used_only_for_final_evaluation": True,
        "asymmetric_cost_scenario": CURRENT_SCENARIO,
        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
        "tau_selection_primary_metric": TAU_SELECTION_PRIMARY_METRIC,
        "model_hyperparameters_selected_by": "Train pooled 5-fold OOF Raw_AsymmetricMAE (scenario-specific)",
    }
    atomic_write_json(metadata, model_dir / "final_model_metadata.json")
    return model_dir, model_path


def build_val_unlabeled_prediction_df(
    ids,
    match_ids,
    raw_pred,
    specs,
    selected_tau,
):
    upward_pred, upward_idx = threshold_projection(raw_pred, specs, 0.0)
    nearest_pred, nearest_idx = threshold_projection(raw_pred, specs, 0.5)
    downward_pred, downward_idx = threshold_projection(raw_pred, specs, 1.0)
    ltp_pred, ltp_idx = threshold_projection(raw_pred, specs, selected_tau)

    return pd.DataFrame({
        ID_COL: np.asarray(ids, dtype=str),
        "_match_id": np.asarray(match_ids, dtype=str),
        "raw_continuous_prediction_mm": np.asarray(raw_pred, dtype=float),
        "Upward_predicted_spec_rank": upward_idx,
        "Upward_prediction_mm": upward_pred,
        "Nearest_predicted_spec_rank": nearest_idx,
        "Nearest_prediction_mm": nearest_pred,
        "Downward_predicted_spec_rank": downward_idx,
        "Downward_prediction_mm": downward_pred,
        "LTP_predicted_spec_rank": ltp_idx,
        "LTP_prediction_mm": ltp_pred,
        "selected_LTP_tau": float(selected_tau),
        "asymmetric_cost_scenario": CURRENT_SCENARIO,
        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
    })


def append_val_errors_and_flags(df, y_true, true_idx):
    out = df.copy()
    y_true = np.asarray(y_true, dtype=float)
    true_idx = np.asarray(true_idx, dtype=int)
    out["true_coil_diameter_mm"] = y_true
    out["true_spec_rank"] = true_idx

    raw_err = out["raw_continuous_prediction_mm"].to_numpy(dtype=float) - y_true
    out["raw_signed_error_mm"] = raw_err
    out["raw_absolute_error_mm"] = np.abs(raw_err)

    for mapping_key in MAPPING_KEYS:
        pred = out[f"{mapping_key}_prediction_mm"].to_numpy(dtype=float)
        err = pred - y_true
        ae = np.abs(err)
        out[f"{mapping_key}_signed_error_mm"] = err
        out[f"{mapping_key}_absolute_error_mm"] = ae
        out[f"{mapping_key}_exact_match"] = ae <= SPEC_MATCH_ATOL
        out[f"{mapping_key}_clinical_approx_match_le_1mm"] = (
            ae <= CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL
        )
        out[f"{mapping_key}_exact_or_undersizing_agreement_le_1mm"] = (
            (err >= -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL)
            & (err <= SPEC_MATCH_ATOL)
        )
        out[f"{mapping_key}_marked_underestimate_lt_minus1mm"] = (
            err < -CLINICAL_TOLERANCE_MM - SPEC_MATCH_ATOL
        )
        out[f"{mapping_key}_marked_overestimate_gt_plus1mm"] = (
            err > CLINICAL_TOLERANCE_MM + SPEC_MATCH_ATOL
        )
    return out


def main():
    run_projection_self_tests()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    VAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    VAL_PRED_ROOT.mkdir(parents=True, exist_ok=True)

    SHARED_BASE_ROOT = OUTPUT_ROOT / "_Shared_Base_Regression"
    COMPARISON_ROOT = OUTPUT_ROOT / "_Mapping_Comparison"
    MAPPING_OUTPUT_ROOTS = {key: OUTPUT_ROOT / key for key in MAPPING_KEYS}
    SHARED_BASE_ROOT.mkdir(parents=True, exist_ok=True)
    COMPARISON_ROOT.mkdir(parents=True, exist_ok=True)
    for root in MAPPING_OUTPUT_ROOTS.values():
        root.mkdir(parents=True, exist_ok=True)

    VAL_MAPPING_ROOTS = {key: VAL_OUTPUT_ROOT / key for key in MAPPING_KEYS}
    VAL_COMPARISON_ROOT = VAL_OUTPUT_ROOT / "_Mapping_Comparison"
    for root in VAL_MAPPING_ROOTS.values():
        root.mkdir(parents=True, exist_ok=True)
    VAL_COMPARISON_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("First-coil diameter regression: scenario-weighted Train-only 5-fold tuning -> 100% Train final refit -> independent Val")
    print(f"ASYMMETRIC TAU SCENARIO: {CURRENT_SCENARIO} | "
          f"under={UNDERPREDICTION_COST_WEIGHT:g}, over={OVERPREDICTION_COST_WEIGHT:g} | "
          f"tau objective={TAU_SELECTION_PRIMARY_METRIC}")
    print("=" * 120)
    print(f"Train tuning root : {OUTPUT_ROOT}")
    print(f"Final model root  : {MODEL_ROOT}")
    print(f"Val output root   : {VAL_OUTPUT_ROOT}")
    print(f"CV                : exact-spec StratifiedKFold, {N_SPLITS} folds, random_state={RANDOM_STATE}")
    print(f"Candidate workers : {N_JOBS}")
    print(f"Mappings          : Upward(tau=0) | Nearest(tau=0.5) | Downward(tau=1) | LTP")
    print(f"OOF/Val bootstrap : {N_BOOTSTRAP_CI} patient resamples; seed={CI_RANDOM_STATE}")
    print("Val labels are not loaded until all final Train models have been fitted and Val feature predictions generated.")
    print("=" * 120)

    path_check = build_path_check_df()
    atomic_write_csv(path_check, OUTPUT_ROOT / "00_path_check.csv")
    atomic_write_csv(path_check, VAL_OUTPUT_ROOT / "00_Reg_path_check.csv")
    missing = path_check.loc[~path_check["exists"], "path"].tolist()
    if missing:
        for p in missing:
            print("[MISSING]", p)
        raise FileNotFoundError(
            f' contains {len(missing)} input paths are missing. See 00_path_check.csv.'
        )

    label_master = load_label_table(LABEL_PATH)
    specs, median_step = build_spec_catalog(label_master)
    cv_splits, fold_assignment, fold_df, fold_balance, split_warnings = build_fixed_cv(
        label_master, specs
    )

    model_specs = build_model_specs()
    save_environment_info(OUTPUT_ROOT)
    save_global_protocol(OUTPUT_ROOT, specs, median_step, model_specs)

    train_spec_mapping_df = pd.DataFrame({
        "spec_rank": np.arange(len(specs), dtype=int),
        "coil_diameter_mm": specs,
        "Train_n": [
            int(np.sum(np.isclose(label_master[LABEL_COL].to_numpy(dtype=float), s, atol=SPEC_MATCH_ATOL, rtol=0.0)))
            for s in specs
        ],
    })
    atomic_write_csv(
        train_spec_mapping_df,
        OUTPUT_ROOT / "00_Train_fixed_coil_specification_mapping.csv",
    )
    atomic_write_csv(
        train_spec_mapping_df,
        MODEL_ROOT / "00_Reg_Train_fixed_coil_specification_mapping.csv",
    )
    atomic_write_csv(
        train_spec_mapping_df,
        VAL_OUTPUT_ROOT / "00_Reg_Train_fixed_coil_specification_mapping.csv",
    )
    atomic_write_csv(fold_df, OUTPUT_ROOT / "00_fixed_5fold_assignments.csv")
    atomic_write_csv(fold_balance, OUTPUT_ROOT / "00_fixed_5fold_specification_balance.csv")
    atomic_write_csv(
        pd.DataFrame({"warning": split_warnings}) if split_warnings
        else pd.DataFrame([{"warning": "No StratifiedKFold warning"}]),
        OUTPUT_ROOT / "00_fixed_5fold_splitter_warnings.csv",
    )

    train_bootstrap_indices = make_paired_bootstrap_indices(
        n_samples=len(label_master),
        n_bootstrap=N_BOOTSTRAP_CI,
        seed=CI_RANDOM_STATE,
    )
    atomic_write_npy(
        train_bootstrap_indices,
        OUTPUT_ROOT / "00_Train_OOF_bootstrap_patient_indices.npy",
    )

    audit_rows = []
    best_base_rows = []
    mapping_summary_rows = []
    paired_difference_rows = []
    error_rows = []

    total_searches = len(DATASETS) * len(model_specs)
    counter = 0
    overall_start = time.time()

    for dataset_idx, (dataset_name, feature_path) in enumerate(DATASETS.items(), start=1):
        print("\n" + "#" * 120)
        print(f"TRAIN TUNING DATASET {dataset_idx}/{len(DATASETS)}: {dataset_name}")
        print(f"Input: {feature_path}")
        print("#" * 120)

        try:
            X, y, ids, feature_cols, audit = load_feature_table(feature_path, label_master)
            audit_rows.append({
                "dataset": dataset_name,
                "train_feature_file": str(feature_path),
                **audit,
            })
            audit_df = pd.DataFrame(audit_rows)
            atomic_write_csv(audit_df, OUTPUT_ROOT / "00_data_audit.csv")
        except Exception as exc:
            error_rows.append({
                "dataset": dataset_name,
                "model_key": "",
                "stage": "Train_data_loading",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
            })
            atomic_write_csv(pd.DataFrame(error_rows), OUTPUT_ROOT / "00_errors.csv")
            print("[DATA ERROR]", exc)
            if not CONTINUE_ON_ERROR:
                raise
            continue

        print(
            f"[TRAIN DATA] n={audit['n_samples']} | p={audit['n_features']} | "
            f"target specs={audit['target_unique_specs']}"
        )

        for model_spec in model_specs:
            counter += 1
            candidates = generate_candidates(model_spec, dataset_name)
            print("\n" + "-" * 120)
            print(f"[{counter:03d}/{total_searches}] {dataset_name} | {model_spec.display_name}")
            print(
                f"search={model_spec.search_method}; candidates={len(candidates)}; "
                f"5-fold fits≈{len(candidates) * N_SPLITS}"
            )

            model_root = SHARED_BASE_ROOT / safe_name(dataset_name) / safe_name(model_spec.key)
            model_root.mkdir(parents=True, exist_ok=True)
            model_start = time.time()

            try:
                gpu_model_keys = {
                    "R09_XGBoost",
                    "R10_LightGBM",
                }

                candidate_n_jobs = (
                    1 if model_spec.key in gpu_model_keys else N_JOBS
                )

                base_cache_key = (dataset_name, model_spec.key)
                if base_cache_key in BASE_CANDIDATE_CACHE:
                    print(f"[REUSE TRAIN-OOF CANDIDATE PREDICTIONS] {base_cache_key} "
                          "(reselecting best parameters by this scenario's Raw_AsymmetricMAE)")
                    base_results = BASE_CANDIDATE_CACHE[base_cache_key]
                else:
                    base_results = Parallel(
                        n_jobs=candidate_n_jobs,
                        backend=PARALLEL_BACKEND,
                        verbose=0,
                        pre_dispatch=candidate_n_jobs,
                    )(
                        delayed(evaluate_base_candidate)(
                            candidate_index=i,
                            model_key=model_spec.key,
                            params=params,
                            X=X,
                            y=y,
                            cv_splits=cv_splits,
                            dataset_name=dataset_name,
                            specs=specs,
                        )
                        for i, params in enumerate(candidates)
                    )
                    BASE_CANDIDATE_CACHE[base_cache_key] = base_results

                for candidate_row in base_results:
                    candidate_row["asymmetric_cost_scenario"] = CURRENT_SCENARIO
                    candidate_row["underprediction_cost_weight"] = UNDERPREDICTION_COST_WEIGHT
                    candidate_row["overprediction_cost_weight"] = OVERPREDICTION_COST_WEIGHT
                    if candidate_row["status"] == "SUCCESS":
                        candidate_row["Raw_AsymmetricMAE"] = asymmetric_mae(
                            y, candidate_row["oof_raw"]
                        )

                valid = [r for r in base_results if r["status"] == "SUCCESS"]
                failed = [r for r in base_results if r["status"] != "SUCCESS"]
                if not valid:
                    raise RuntimeError('All base hyperparameter candidates failed.')

                base_table = pd.DataFrame([
                    {k: v for k, v in r.items() if k not in {"params", "oof_raw", "traceback"}}
                    for r in base_results
                ])
                atomic_write_csv(base_table, model_root / "01_all_base_candidate_OOF_raw_metrics.csv")

                if failed:
                    atomic_write_csv(
                        pd.DataFrame([
                            {k: v for k, v in r.items() if k not in {"params", "oof_raw"}}
                            for r in failed
                        ]),
                        model_root / "02_base_candidate_errors.csv",
                    )

                best_base = select_best_base_candidate(valid)
                best_params = best_base["params"]
                oof_raw = np.asarray(best_base["oof_raw"], dtype=float)

                raw_bootstrap = bootstrap_raw_metric_distributions(
                    y_true=y,
                    raw_pred=oof_raw,
                    bootstrap_indices=train_bootstrap_indices,
                )

                best_base_summary = {
                    "dataset": dataset_name,
                    "feature_file": str(feature_path),
                    "model_key": model_spec.key,
                    "model": model_spec.display_name,
                    "family": model_spec.family,
                    "search_method": model_spec.search_method,
                    "asymmetric_cost_scenario": CURRENT_SCENARIO,
                    "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
                    "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
                    "n_samples": audit["n_samples"],
                    "n_features": audit["n_features"],
                    "best_candidate_index": int(best_base["candidate_index"]),
                    "best_params_json": best_base["params_json"],
                    "hyperparameter_selection_primary_metric": "Raw_AsymmetricMAE",
                    "Raw_AsymmetricMAE": best_base["Raw_AsymmetricMAE"],
                    "Raw_MAE": best_base["Raw_MAE"],
                    "Raw_RMSE": best_base["Raw_RMSE"],
                    "Raw_R2": best_base["Raw_R2"],
                    "Raw_CCC": best_base["Raw_CCC"],
                    "TieBreak_Nearest_ExactMatchRate": best_base[
                        "TieBreak_Nearest_ExactMatchRate"
                    ],
                    "TieBreak_Nearest_ClinicalApproxMatchRate_le_1mm": best_base[
                        "TieBreak_Nearest_ClinicalApproxMatchRate_le_1mm"
                    ],
                }
                for k, v in best_params.items():
                    best_base_summary[f"best_param__{k}"] = v
                add_percentile_ci_fields(best_base_summary, raw_bootstrap)

                best_base_rows.append(best_base_summary)
                atomic_write_csv(
                    pd.DataFrame([best_base_summary]),
                    model_root / "03_best_base_hyperparameters_and_OOF_raw_metrics.csv",
                )
                atomic_write_csv(
                    pd.DataFrame(best_base_rows),
                    SHARED_BASE_ROOT / "00_all_best_base_hyperparameters_and_OOF_raw_metrics.csv",
                )

                tau_rows, tau_pred_cache = evaluate_tau_grid(y, oof_raw, specs)
                selected_tau_row, tau_meta = select_tau(tau_rows)
                selected_tau = float(selected_tau_row["tau"])

                tau_df = pd.DataFrame(tau_rows)
                tau_df["minimum_AsymmetricMAE"] = tau_meta["minimum_AsymmetricMAE"]
                tau_df["tied_for_minimum_AsymmetricMAE"] = np.isclose(
                    tau_df["AsymmetricMAE"], tau_meta["minimum_AsymmetricMAE"],
                    atol=TIE_TOL, rtol=0.0
                )
                tau_df["asymmetric_cost_scenario"] = CURRENT_SCENARIO
                tau_df["underprediction_cost_weight"] = UNDERPREDICTION_COST_WEIGHT
                tau_df["overprediction_cost_weight"] = OVERPREDICTION_COST_WEIGHT
                tau_df["tau_selection_objective"] = TAU_SELECTION_PRIMARY_METRIC
                tau_df["selected"] = np.isclose(
                    tau_df["tau"], selected_tau, atol=TIE_TOL, rtol=0.0
                )
                ltp_model_root = (
                    MAPPING_OUTPUT_ROOTS["LTP"]
                    / safe_name(dataset_name)
                    / safe_name(model_spec.key)
                )
                ltp_model_root.mkdir(parents=True, exist_ok=True)
                atomic_write_csv(
                    tau_df,
                    ltp_model_root / "04_LTP_tau_5fold_OOF_selection.csv",
                )

                point_metrics_by_mapping = {}
                bootstrap_by_mapping = {}

                for mapping_key in MAPPING_KEYS:
                    cfg = MAPPING_CONFIG[mapping_key]
                    mapping_root = (
                        MAPPING_OUTPUT_ROOTS[mapping_key]
                        / safe_name(dataset_name)
                        / safe_name(model_spec.key)
                    )
                    mapping_root.mkdir(parents=True, exist_ok=True)

                    tau_used = mapping_tau(
                        mapping_key,
                        selected_tau if mapping_key == "LTP" else None,
                    )
                    mapped_pred, mapped_idx = apply_mapping(
                        mapping_key,
                        oof_raw,
                        specs,
                        selected_tau if mapping_key == "LTP" else None,
                    )
                    metrics = mapped_metrics(y, mapped_pred, specs)
                    mapped_bootstrap = bootstrap_mapped_metric_distributions(
                        y_true=y,
                        mapped_pred=mapped_pred,
                        specs=specs,
                        bootstrap_indices=train_bootstrap_indices,
                    )
                    point_metrics_by_mapping[mapping_key] = metrics
                    bootstrap_by_mapping[mapping_key] = mapped_bootstrap

                    summary = {
                        "dataset": dataset_name,
                        "feature_file": str(feature_path),
                        "model_key": model_spec.key,
                        "model": model_spec.display_name,
                        "family": model_spec.family,
                        "mapping": mapping_key,
                        "projection_method": cfg["projection_method"],
                        "asymmetric_cost_scenario": CURRENT_SCENARIO,
                        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
                        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
                        "tau_selection_objective": TAU_SELECTION_PRIMARY_METRIC,
                        "n_samples": audit["n_samples"],
                        "n_features": audit["n_features"],
                        "best_base_candidate_index": int(best_base["candidate_index"]),
                        "best_base_params_json": best_base["params_json"],
                        "selected_tau": float(tau_used),
                        **{k: best_base[k] for k in RAW_METRIC_KEYS},
                        **metrics,
                    }
                    add_percentile_ci_fields(summary, raw_bootstrap)
                    add_percentile_ci_fields(summary, mapped_bootstrap)
                    mapping_summary_rows.append(summary)

                    pred_df = build_prediction_df(
                        ids=ids,
                        fold_assignment=fold_assignment,
                        y=y,
                        raw_pred=oof_raw,
                        mapped_pred=mapped_pred,
                        mapped_idx=mapped_idx,
                        specs=specs,
                        mapping_key=mapping_key,
                        selected_tau=tau_used,
                    )
                    atomic_write_csv(pred_df, mapping_root / "05_best_OOF_predictions.csv")

                    fold_metrics = fold_metric_rows(
                        y_true=y,
                        raw_pred=oof_raw,
                        mapped_pred=mapped_pred,
                        fold_assignment=fold_assignment,
                        specs=specs,
                    )
                    fold_metrics.insert(0, "mapping", mapping_key)
                    fold_metrics.insert(1, "selected_tau", float(tau_used))
                    atomic_write_csv(fold_metrics, mapping_root / "06_best_OOF_fold_metrics.csv")
                    atomic_write_csv(
                        pd.DataFrame([summary]),
                        mapping_root / "07_best_hyperparameters_and_OOF_metrics_with_95CI.csv",
                    )

                model_pair_rows = paired_mapping_difference_rows(
                    dataset_name=dataset_name,
                    model_key=model_spec.key,
                    model_name=model_spec.display_name,
                    point_metrics_by_mapping=point_metrics_by_mapping,
                    bootstrap_distributions_by_mapping=bootstrap_by_mapping,
                )
                paired_difference_rows.extend(model_pair_rows)
                pair_model_root = COMPARISON_ROOT / safe_name(dataset_name) / safe_name(model_spec.key)
                pair_model_root.mkdir(parents=True, exist_ok=True)
                atomic_write_csv(
                    pd.DataFrame(model_pair_rows),
                    pair_model_root / "09_paired_mapping_difference_bootstrap95CI.csv",
                )
                atomic_write_csv(
                    pd.DataFrame(paired_difference_rows),
                    COMPARISON_ROOT / "00_all_paired_mapping_difference_bootstrap95CI.csv",
                )

                all_mapping_df = pd.DataFrame(mapping_summary_rows)
                for key in MAPPING_KEYS:
                    one_mapping_df = all_mapping_df.loc[all_mapping_df["mapping"] == key].copy()
                    if not one_mapping_df.empty:
                        atomic_write_csv(
                            one_mapping_df,
                            MAPPING_OUTPUT_ROOTS[key] / f"00_all_models_{key}_OOF_metrics.csv",
                        )

                print(
                    f"[BEST BASE {CURRENT_SCENARIO}] RawAsymMAE={best_base['Raw_AsymmetricMAE']:.4f}; "
                    f"RawMAE={best_base['Raw_MAE']:.4f}; "
                    f"RawRMSE={best_base['Raw_RMSE']:.4f}; "
                    f"RawR2={best_base['Raw_R2']:.4f}; RawCCC={best_base['Raw_CCC']:.4f}"
                )
                print(
                    f"[LTP {CURRENT_SCENARIO}] tau={selected_tau:.2f}; "
                    f"AsymmetricMAE={selected_tau_row['AsymmetricMAE']:.4f}; "
                    f"mapped_MAE={selected_tau_row['MAE']:.4f}; "
                    f"Exact={selected_tau_row['ExactMatchRate']:.4f}; "
                    f"<=1mm={selected_tau_row['ClinicalApproxMatchRate_le_1mm']:.4f}"
                )
                print(f"[TIME] {(time.time() - model_start) / 60:.2f} min")

            except Exception as exc:
                error_rows.append({
                    "dataset": dataset_name,
                    "model_key": model_spec.key,
                    "model": model_spec.display_name,
                    "stage": "Train_base_tuning_or_mapping",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                atomic_write_csv(pd.DataFrame(error_rows), OUTPUT_ROOT / "00_errors.csv")
                print(f"[MODEL ERROR] {model_spec.display_name}: {exc}")
                if not CONTINUE_ON_ERROR:
                    raise

    if mapping_summary_rows:
        mapping_df = pd.DataFrame(mapping_summary_rows)
        for key in MAPPING_KEYS:
            one_mapping_df = mapping_df.loc[mapping_df["mapping"] == key].copy()
            if one_mapping_df.empty:
                continue
            atomic_write_csv(
                one_mapping_df,
                MAPPING_OUTPUT_ROOTS[key] / f"00_all_models_{key}_OOF_metrics.csv",
            )
            ranked_one = model_mapping_rank(one_mapping_df)
            atomic_write_csv(
                ranked_one,
                MAPPING_OUTPUT_ROOTS[key] / f"00_{key}_model_ranking_by_dataset_AsymmetricMAE.csv",
            )
    else:
        mapping_df = pd.DataFrame()

    print("\n" + "=" * 120)
    print("STAGE 2: 100% Train final refit + model saving + unlabeled Val prediction")
    print("=" * 120)

    final_training_rows = []
    final_error_rows = []
    val_feature_audit_rows = []
    val_prediction_store = {}

    best_base_df = pd.DataFrame(best_base_rows)
    ltp_df = (
        mapping_df.loc[mapping_df["mapping"] == "LTP"].copy()
        if not mapping_df.empty else pd.DataFrame()
    )

    if not best_base_df.empty and not ltp_df.empty:
        for dataset_name, train_feature_path in DATASETS.items():
            try:
                X_full, y_full, train_ids_full, feature_cols_full, audit_full = load_feature_table(
                    train_feature_path, label_master
                )
            except Exception as exc:
                final_error_rows.append({
                    "stage": "full_train_dataset_loading",
                    "dataset": dataset_name,
                    "model_key": "",
                    "model": "",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                if not CONTINUE_ON_ERROR:
                    raise
                continue

            for model_spec in model_specs:
                final_start = time.time()
                try:
                    best_hit = best_base_df.loc[
                        (best_base_df["dataset"] == dataset_name)
                        & (best_base_df["model_key"] == model_spec.key)
                    ]
                    ltp_hit = ltp_df.loc[
                        (ltp_df["dataset"] == dataset_name)
                        & (ltp_df["model_key"] == model_spec.key)
                    ]
                    if len(best_hit) != 1 or len(ltp_hit) != 1:
                        raise RuntimeError(
                            f'Could not uniquely identify the best parameters or LTP tau: dataset={dataset_name}, model={model_spec.key}, best={len(best_hit)}, ltp={len(ltp_hit)}'
                        )

                    best_row = best_hit.iloc[0]
                    best_params = json.loads(str(best_row["best_params_json"]))
                    selected_tau = float(ltp_hit.iloc[0]["selected_tau"])

                    fit_seed = stable_seed("full_train_final_fit", dataset_name, model_spec.key)
                    final_cache_key = (
                        dataset_name, model_spec.key,
                        json.dumps(json_safe(best_params), sort_keys=True, ensure_ascii=False),
                    )
                    prior_artifact = FINAL_ESTIMATOR_CACHE.get(final_cache_key)
                    if prior_artifact is not None and Path(prior_artifact).is_file():
                        print(f"[REUSE EXACT MATCH FULL TRAIN FIT] {final_cache_key[:2]}")
                        final_estimator = load(prior_artifact)
                    else:
                        final_estimator = build_estimator(model_spec.key, best_params, fit_seed)
                        if model_spec.key == "R04_Linear_SVR":
                            with warnings.catch_warnings():
                                warnings.filterwarnings("error", category=ConvergenceWarning)
                                final_estimator.fit(X_full, y_full)
                        else:
                            final_estimator.fit(X_full, y_full)

                    final_fit_seconds = time.time() - final_start
                    val_feature_path = VAL_DATASETS[dataset_name]

                    model_dir, model_path = save_final_model_artifacts(
                        estimator=final_estimator,
                        dataset_name=dataset_name,
                        model_spec=model_spec,
                        feature_cols=feature_cols_full,
                        best_params=best_params,
                        selected_tau=selected_tau,
                        specs=specs,
                        fit_seed=fit_seed,
                        train_feature_path=train_feature_path,
                        val_feature_path=val_feature_path,
                    )

                    FINAL_ESTIMATOR_CACHE[final_cache_key] = str(model_path)

                    final_training_rows.append({
                        "dataset": dataset_name,
                        "model_key": model_spec.key,
                        "model": model_spec.display_name,
                        "family": model_spec.family,
                        "n_train": int(len(y_full)),
                        "n_features": int(len(feature_cols_full)),
                        "n_train_fixed_specs": int(len(specs)),
                        "training_mode": "FULL_TRAIN_SINGLE_FIT_AFTER_5FOLD_TUNING",
                        "final_fit_seconds": float(final_fit_seconds),
                        "best_params_json": json.dumps(json_safe(best_params), ensure_ascii=False, sort_keys=True),
                        "asymmetric_cost_scenario": CURRENT_SCENARIO,
                        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
                        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
                        "tau_selection_objective": TAU_SELECTION_PRIMARY_METRIC,
                        "selected_LTP_tau": selected_tau,
                        "fit_seed": int(fit_seed),
                        "model_directory": str(model_dir),
                        "model_file": str(model_path),
                        "model_file_exists": bool(model_path.exists()),
                        "model_file_size_bytes": int(model_path.stat().st_size),
                        "train_feature_file": str(train_feature_path),
                        "train_label_file": str(LABEL_PATH),
                        "status": "SUCCESS",
                    })
                    atomic_write_csv(
                        pd.DataFrame(final_training_rows),
                        MODEL_ROOT / "00_Reg_model_training_summary.csv",
                    )

                    X_val, val_ids, val_match_ids, val_audit = load_validation_feature_only(
                        val_feature_path,
                        feature_cols_full,
                        train_ids=train_ids_full,
                    )
                    val_feature_audit_rows.append({
                        "dataset": dataset_name,
                        "model_key": model_spec.key,
                        "model": model_spec.display_name,
                        "val_feature_file": str(val_feature_path),
                        **val_audit,
                    })

                    val_raw = np.asarray(final_estimator.predict(X_val), dtype=float).ravel()
                    if not np.isfinite(val_raw).all():
                        raise RuntimeError('Continuous validation predictions from the final model contain NaN or Inf.')

                    pred_dir = VAL_PRED_ROOT / safe_name(dataset_name) / safe_name(model_spec.key)
                    pred_dir.mkdir(parents=True, exist_ok=True)
                    unlabeled_pred_df = build_val_unlabeled_prediction_df(
                        ids=val_ids,
                        match_ids=val_match_ids,
                        raw_pred=val_raw,
                        specs=specs,
                        selected_tau=selected_tau,
                    )
                    unlabeled_path = pred_dir / "Val_predictions_UNLABELED_all_4mappings.csv"
                    atomic_write_csv(
                        unlabeled_pred_df.drop(columns=["_match_id"]),
                        unlabeled_path,
                    )

                    val_prediction_store[(dataset_name, model_spec.key)] = {
                        "dataset_name": dataset_name,
                        "model_spec": model_spec,
                        "ids": np.asarray(val_ids, dtype=str),
                        "match_ids": np.asarray(val_match_ids, dtype=str),
                        "raw_pred": np.asarray(val_raw, dtype=float),
                        "unlabeled_df": unlabeled_pred_df,
                        "pred_dir": pred_dir,
                        "prediction_file_unlabeled": unlabeled_path,
                        "n_features": int(len(feature_cols_full)),
                        "best_params": best_params,
                        "selected_tau": selected_tau,
                        "model_file": str(model_path),
                        "train_feature_file": str(train_feature_path),
                        "val_feature_file": str(val_feature_path),
                    }

                    print(
                        f"[FINAL TRAIN SAVED] {dataset_name} | {model_spec.display_name} | {model_path}"
                    )
                    print(
                        f"[VAL PRED WITHOUT LABEL] {dataset_name} | {model_spec.display_name} | n={len(val_ids)}"
                    )

                except Exception as exc:
                    final_error_rows.append({
                        "stage": "full_train_fit_model_save_or_val_feature_prediction",
                        "dataset": dataset_name,
                        "model_key": model_spec.key,
                        "model": model_spec.display_name,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "elapsed_seconds": float(time.time() - final_start),
                        "traceback": traceback.format_exc(),
                    })
                    print(f"[FINAL/VAL-FEATURE ERROR] {dataset_name} | {model_spec.display_name}: {exc}")
                    if not CONTINUE_ON_ERROR:
                        raise

                if final_error_rows:
                    atomic_write_csv(
                        pd.DataFrame(final_error_rows),
                        VAL_OUTPUT_ROOT / "00_Reg_errors.csv",
                    )
                if val_feature_audit_rows:
                    atomic_write_csv(
                        pd.DataFrame(val_feature_audit_rows),
                        VAL_OUTPUT_ROOT / "00_Reg_Val_feature_prediction_audit.csv",
                    )

    if val_prediction_store:
        combined_unlabeled = []
        for (dataset_name, model_key), store in val_prediction_store.items():
            df = store["unlabeled_df"].copy()
            df.insert(0, "dataset", dataset_name)
            df.insert(1, "model_key", model_key)
            df.insert(2, "model", store["model_spec"].display_name)
            combined_unlabeled.append(df.drop(columns=["_match_id"]))
        atomic_write_csv(
            pd.concat(combined_unlabeled, ignore_index=True),
            VAL_OUTPUT_ROOT / "00_Reg_all_Val_predictions_UNLABELED.csv",
        )

    print("\n" + "=" * 120)
    print("STAGE 3: load Val labels only for independent final performance evaluation")
    print("=" * 120)

    val_metric_rows = []
    val_raw_metric_rows = []
    val_pair_rows = []
    val_labeled_prediction_frames = []

    try:
        val_labels = load_validation_labels_with_train_specs(VAL_LABEL_PATH, specs)

        train_match_ids = set(label_master[ID_COL].astype(str).map(normalize_id))
        val_match_set = set(val_labels["_match_id"])
        overlap = sorted(train_match_ids & val_match_set)
        if overlap:
            raise ValueError(
                f'Training and validation labels contain {len(overlap)} duplicate IDs; examples: {overlap[:10]}'
            )

        val_spec_distribution = (
            val_labels.groupby(["true_spec_rank", LABEL_COL]).size().reset_index(name="n")
        )
        atomic_write_csv(
            val_spec_distribution,
            VAL_OUTPUT_ROOT / "00_Reg_Val_fixed_Train_spec_distribution.csv",
        )

        val_bootstrap_indices = make_paired_bootstrap_indices(
            n_samples=len(val_labels),
            n_bootstrap=N_BOOTSTRAP_CI,
            seed=CI_RANDOM_STATE,
        )
        atomic_write_npy(
            val_bootstrap_indices,
            VAL_OUTPUT_ROOT / "00_Reg_Val_bootstrap_patient_indices.npy",
        )

        val_lookup = val_labels.set_index("_match_id", drop=False)

        for (dataset_name, model_key), store in val_prediction_store.items():
            model_spec = store["model_spec"]
            try:
                match_ids = store["match_ids"]
                missing = sorted(set(match_ids) - set(val_lookup.index))
                extra = sorted(set(val_lookup.index) - set(match_ids))
                if missing or extra:
                    raise ValueError(
                        f'Validation prediction and label IDs differ: missing_label={len(missing)}, extra_label={len(extra)}, missing_examples={missing[:5]}, extra_examples={extra[:5]}'
                    )

                aligned = val_lookup.loc[match_ids]
                y_val = aligned[LABEL_COL].to_numpy(dtype=float)
                true_idx = aligned["true_spec_rank"].to_numpy(dtype=int)
                raw_pred = store["raw_pred"]
                selected_tau = float(store["selected_tau"])

                labeled_df = append_val_errors_and_flags(
                    store["unlabeled_df"], y_val, true_idx
                )
                labeled_path = store["pred_dir"] / "Val_predictions_WITH_LABELS_and_errors.csv"
                atomic_write_csv(labeled_df.drop(columns=["_match_id"]), labeled_path)

                labeled_global = labeled_df.copy()
                labeled_global.insert(0, "dataset", dataset_name)
                labeled_global.insert(1, "model_key", model_key)
                labeled_global.insert(2, "model", model_spec.display_name)
                val_labeled_prediction_frames.append(labeled_global)

                raw_metrics = raw_regression_metrics(y_val, raw_pred)
                raw_bootstrap = bootstrap_raw_metric_distributions(
                    y_true=y_val,
                    raw_pred=raw_pred,
                    bootstrap_indices=val_bootstrap_indices,
                )
                raw_summary = {
                    "cohort": "Val",
                    "evaluation_type": "independent_validation",
                    "dataset": dataset_name,
                    "model_key": model_key,
                    "model": model_spec.display_name,
                    "family": model_spec.family,
                    "n_train": int(len(label_master)),
                    "n_val": int(len(y_val)),
                    "n_features": int(store["n_features"]),
                    "best_params_json": json.dumps(
                        json_safe(store["best_params"]), ensure_ascii=False, sort_keys=True
                    ),
                    "selected_LTP_tau": selected_tau,
                    "model_file": store["model_file"],
                    **raw_metrics,
                }
                add_percentile_ci_fields(raw_summary, raw_bootstrap)
                val_raw_metric_rows.append(raw_summary)

                point_by_mapping = {}
                boot_by_mapping = {}
                for mapping_key in MAPPING_KEYS:
                    tau_used = mapping_tau(
                        mapping_key,
                        selected_tau if mapping_key == "LTP" else None,
                    )
                    mapped_pred, mapped_idx = apply_mapping(
                        mapping_key,
                        raw_pred,
                        specs,
                        selected_tau if mapping_key == "LTP" else None,
                    )
                    metrics = mapped_metrics(y_val, mapped_pred, specs)
                    mapped_boot = bootstrap_mapped_metric_distributions(
                        y_true=y_val,
                        mapped_pred=mapped_pred,
                        specs=specs,
                        bootstrap_indices=val_bootstrap_indices,
                    )
                    point_by_mapping[mapping_key] = metrics
                    boot_by_mapping[mapping_key] = mapped_boot

                    summary = {
                        "cohort": "Val",
                        "evaluation_type": "independent_validation",
                        "dataset": dataset_name,
                        "model_key": model_key,
                        "model": model_spec.display_name,
                        "family": model_spec.family,
                        "mapping": mapping_key,
                        "projection_method": MAPPING_CONFIG[mapping_key]["projection_method"],
                        "asymmetric_cost_scenario": CURRENT_SCENARIO,
                        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
                        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
                        "tau_selection_objective": TAU_SELECTION_PRIMARY_METRIC,
                        "n_train": int(len(label_master)),
                        "n_val": int(len(y_val)),
                        "n_features": int(store["n_features"]),
                        "asymmetric_cost_scenario": CURRENT_SCENARIO,
                        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
                        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
                        "tau_selection_objective": TAU_SELECTION_PRIMARY_METRIC,
                        "best_params_json": json.dumps(
                            json_safe(store["best_params"]), ensure_ascii=False, sort_keys=True
                        ),
                        "selected_tau": float(tau_used),
                        "model_file": store["model_file"],
                        "prediction_file": str(labeled_path),
                        "train_feature_file": store["train_feature_file"],
                        "val_feature_file": store["val_feature_file"],
                        **raw_metrics,
                        **metrics,
                    }
                    add_percentile_ci_fields(summary, raw_bootstrap)
                    add_percentile_ci_fields(summary, mapped_boot)
                    val_metric_rows.append(summary)

                    per_mapping_dir = (
                        VAL_MAPPING_ROOTS[mapping_key]
                        / safe_name(dataset_name)
                        / safe_name(model_key)
                    )
                    per_mapping_dir.mkdir(parents=True, exist_ok=True)
                    atomic_write_csv(
                        pd.DataFrame([summary]),
                        per_mapping_dir / "Val_metrics_with_95CI.csv",
                    )

                pair_rows = paired_mapping_difference_rows(
                    dataset_name=dataset_name,
                    model_key=model_key,
                    model_name=model_spec.display_name,
                    point_metrics_by_mapping=point_by_mapping,
                    bootstrap_distributions_by_mapping=boot_by_mapping,
                )
                val_pair_rows.extend(pair_rows)
                pair_dir = VAL_COMPARISON_ROOT / safe_name(dataset_name) / safe_name(model_key)
                pair_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_csv(
                    pd.DataFrame(pair_rows),
                    pair_dir / "Val_paired_mapping_difference_bootstrap95CI.csv",
                )

                print(
                    f"[VAL] {dataset_name} | {model_spec.display_name} | "
                    f"RawMAE={raw_metrics['Raw_MAE']:.4f}; "
                    f"UpwardMAE={point_by_mapping['Upward']['MAE']:.4f}; "
                    f"NearestMAE={point_by_mapping['Nearest']['MAE']:.4f}; "
                    f"DownwardMAE={point_by_mapping['Downward']['MAE']:.4f}; "
                    f"LTPMAE={point_by_mapping['LTP']['MAE']:.4f}"
                )

            except Exception as exc:
                final_error_rows.append({
                    "stage": "Val_label_alignment_and_final_evaluation",
                    "dataset": dataset_name,
                    "model_key": model_key,
                    "model": model_spec.display_name,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                if not CONTINUE_ON_ERROR:
                    raise

    except Exception as exc:
        final_error_rows.append({
            "stage": "Val_label_loading_with_fixed_Train_spec_mapping",
            "dataset": "",
            "model_key": "",
            "model": "",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        })
        if not CONTINUE_ON_ERROR:
            raise

    if val_raw_metric_rows:
        val_raw_df = pd.DataFrame(val_raw_metric_rows).sort_values(
            ["dataset", "Raw_AsymmetricMAE", "Raw_MAE", "Raw_RMSE", "Raw_CCC", "Raw_R2"],
            ascending=[True, True, True, True, False, False],
        )
        atomic_write_csv(
            val_raw_df,
            VAL_OUTPUT_ROOT / "00_Reg_Val_raw_continuous_metrics_summary.csv",
        )

    if val_metric_rows:
        val_metrics_df = pd.DataFrame(val_metric_rows)
        atomic_write_csv(
            val_metrics_df,
            VAL_OUTPUT_ROOT / "00_Reg_Val_all_models_four_mapping_metrics.csv",
        )

        for mapping_key in MAPPING_KEYS:
            one = val_metrics_df.loc[val_metrics_df["mapping"] == mapping_key].copy()
            if one.empty:
                continue
            one = one.sort_values(
                [
                    "dataset", "AsymmetricMAE", "MAE", "RMSE", "CCC", "R2",
                    "ExactMatchRate", "ClinicalApproxMatchRate_le_1mm",
                ],
                ascending=[True, True, True, True, False, False, False, False],
            )
            one["rank_by_AsymmetricMAE"] = (
                one.groupby("dataset")["AsymmetricMAE"].rank(method="min", ascending=True).astype(int)
            )
            atomic_write_csv(
                one,
                VAL_MAPPING_ROOTS[mapping_key] / f"00_Reg_Val_all_models_{mapping_key}_metrics.csv",
            )
            atomic_write_csv(
                one,
                VAL_MAPPING_ROOTS[mapping_key] / f"00_Reg_Val_{mapping_key}_model_ranking_by_AsymmetricMAE.csv",
            )

    if val_pair_rows:
        atomic_write_csv(
            pd.DataFrame(val_pair_rows),
            VAL_COMPARISON_ROOT / "00_Reg_Val_all_paired_mapping_difference_bootstrap95CI.csv",
        )

    if val_labeled_prediction_frames:
        atomic_write_csv(
            pd.concat(val_labeled_prediction_frames, ignore_index=True).drop(
                columns=["_match_id"], errors="ignore"
            ),
            VAL_OUTPUT_ROOT / "00_Reg_all_Val_case_predictions_WITH_LABELS.csv",
        )

    if final_training_rows:
        atomic_write_csv(
            pd.DataFrame(final_training_rows),
            MODEL_ROOT / "00_Reg_model_training_summary.csv",
        )

    if final_error_rows:
        atomic_write_csv(
            pd.DataFrame(final_error_rows),
            VAL_OUTPUT_ROOT / "00_Reg_errors.csv",
        )
    else:
        atomic_write_csv(
            pd.DataFrame([{"status": "No final-fit/Val errors", "n_errors": 0}]),
            VAL_OUTPUT_ROOT / "00_Reg_errors.csv",
        )

    if mapping_summary_rows:
        mapping_df = pd.DataFrame(mapping_summary_rows)
        for key in MAPPING_KEYS:
            one_mapping_df = mapping_df.loc[mapping_df["mapping"] == key].copy()
            if one_mapping_df.empty:
                continue
            ranked_one = model_mapping_rank(one_mapping_df)
            atomic_write_csv(
                ranked_one,
                MAPPING_OUTPUT_ROOTS[key] / f"00_{key}_model_ranking_by_dataset_AsymmetricMAE.csv",
            )
            best_one = (
                ranked_one.sort_values(["dataset", "rank_by_mapped_AsymmetricMAE"])
                .groupby("dataset", as_index=False)
                .head(1)
                .reset_index(drop=True)
            )
            atomic_write_csv(
                best_one,
                MAPPING_OUTPUT_ROOTS[key] / f"00_{key}_best_model_per_dataset.csv",
            )

        compare_cols = [
            "dataset", "model_key", "model", "mapping",
            "selected_tau", "underprediction_cost_weight", "overprediction_cost_weight",
            *RAW_METRIC_KEYS, *MAPPED_METRIC_KEYS,
        ]
        atomic_write_csv(
            mapping_df[compare_cols].sort_values(["dataset", "model_key", "mapping"]),
            COMPARISON_ROOT / "00_paired_four_mapping_comparison.csv",
        )

    if paired_difference_rows:
        atomic_write_csv(
            pd.DataFrame(paired_difference_rows),
            COMPARISON_ROOT / "00_all_paired_mapping_difference_bootstrap95CI.csv",
        )

    overall_elapsed = time.time() - overall_start
    run_summary = pd.DataFrame([{
        "n_datasets_planned": len(DATASETS),
        "asymmetric_cost_scenario": CURRENT_SCENARIO,
        "underprediction_cost_weight": UNDERPREDICTION_COST_WEIGHT,
        "overprediction_cost_weight": OVERPREDICTION_COST_WEIGHT,
        "tau_selection_primary_metric": TAU_SELECTION_PRIMARY_METRIC,
        "base_hyperparameter_primary_metric": "Raw_AsymmetricMAE",
        "n_models": len(model_specs),
        "n_model_searches_planned": total_searches,
        "n_successful_base_model_searches": len(best_base_rows),
        "n_final_models_saved": len(final_training_rows),
        "n_Val_model_predictions": len(val_prediction_store),
        "n_Val_mapping_metric_rows": len(val_metric_rows),
        "n_train_tuning_errors": len(error_rows),
        "n_final_or_Val_errors": len(final_error_rows),
        "elapsed_seconds": overall_elapsed,
        "elapsed_hours": overall_elapsed / 3600.0,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "cv": "StratifiedKFold on Train-derived exact coil specifications",
        "n_train_fixed_specs": len(specs),
        "tau_grid": json.dumps(TAU_GRID.tolist()),
        "n_bootstrap_ci": N_BOOTSTRAP_CI,
        "ci_confidence_level": CI_CONFIDENCE_LEVEL,
        "bootstrap_random_state": CI_RANDOM_STATE,
        "Val_used_for_training": False,
        "Val_label_used_only_after_final_Train_fit_and_Val_feature_prediction": True,
    }])
    atomic_write_csv(run_summary, RESULT_ROOT / "00_Reg_Train_Tuning_FinalFit_Val_run_summary.csv")

    print("\n" + "=" * 120)
    print('All tasks completed.')
    print(f"Train tuning root : {OUTPUT_ROOT}")
    print(f"Final model root  : {MODEL_ROOT}")
    print(f"Val output root   : {VAL_OUTPUT_ROOT}")
    print(f"Successful Train searches: {len(best_base_rows)}/{total_searches}")
    print(f"Final models saved       : {len(final_training_rows)}")
    print(f"Val predictions generated: {len(val_prediction_store)}")
    print(f"Elapsed: {overall_elapsed / 3600:.2f} h")
    print("=" * 120)


def run_all_asymmetric_scenarios():
    
    global CURRENT_SCENARIO, UNDERPREDICTION_COST_WEIGHT, OVERPREDICTION_COST_WEIGHT
    global RESULT_ROOT, OUTPUT_ROOT, MODEL_ROOT, VAL_OUTPUT_ROOT, VAL_PRED_ROOT

    RESULT_BASE_ROOT.mkdir(parents=True, exist_ok=True)
    summary_train, summary_val = [], []
    for scenario, under_weight, over_weight in ASYMMETRIC_SCENARIOS:
        CURRENT_SCENARIO = scenario
        UNDERPREDICTION_COST_WEIGHT = float(under_weight)
        OVERPREDICTION_COST_WEIGHT = float(over_weight)
        RESULT_ROOT = RESULT_BASE_ROOT / scenario
        OUTPUT_ROOT = RESULT_ROOT / "Hyperparameter_Tuning_5Fold_Interal_train_Merge"
        MODEL_ROOT = RESULT_ROOT / "Model_Merge"
        VAL_OUTPUT_ROOT = RESULT_ROOT / "Interal_train_training_Val_Merge"
        VAL_PRED_ROOT = VAL_OUTPUT_ROOT / "Predictions" / "Regression_11_models"

        print("\n" + "=" * 120)
        print(f"RUN {scenario}: under {under_weight:g} : over {over_weight:g}; "
              f"output={RESULT_ROOT}")
        print("=" * 120)
        main()

        train_ltp = OUTPUT_ROOT / "LTP" / "00_all_models_LTP_OOF_metrics.csv"
        val_all = VAL_OUTPUT_ROOT / "00_Reg_Val_all_models_four_mapping_metrics.csv"
        if train_ltp.exists():
            df = pd.read_csv(train_ltp)
            df.insert(0, "scenario", scenario)
            summary_train.append(df)
        if val_all.exists():
            df = pd.read_csv(val_all)
            df = df.loc[df["mapping"] == "LTP"].copy()
            df.insert(0, "scenario", scenario)
            summary_val.append(df)

    if summary_train:
        atomic_write_csv(pd.concat(summary_train, ignore_index=True),
                         RESULT_BASE_ROOT / "00_four_scenarios_Train_OOF_LTP_comparison.csv")
    if summary_val:
        atomic_write_csv(pd.concat(summary_val, ignore_index=True),
                         RESULT_BASE_ROOT / "00_four_scenarios_Val_LTP_comparison.csv")

    print("\n[ALL FOUR COST SCENARIOS COMPLETE]")
    print(f"Output root: {RESULT_BASE_ROOT}")
    print(f"Trained-model searches cached: {len(BASE_CANDIDATE_CACHE)}")
    print(f"Distinct full-Train hyperparameter fits stored: {len(FINAL_ESTIMATOR_CACHE)}")


if __name__ == "__main__":
    run_all_asymmetric_scenarios()
