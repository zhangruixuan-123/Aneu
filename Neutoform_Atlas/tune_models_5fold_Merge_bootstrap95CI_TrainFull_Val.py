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

import ast
import inspect
import json
import math
import platform
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import dump
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    make_scorer,
    recall_score,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    precision_score,
    matthews_corrcoef,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    import xgboost
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        'Missing XGBoost. Run: pip install xgboost'
    ) from e

try:
    import lightgbm
    from lightgbm import LGBMClassifier
except ImportError as e:
    raise ImportError(
        'Missing LightGBM. Run: pip install lightgbm'
    ) from e

try:
    import catboost
    from catboost import CatBoostClassifier
except ImportError as e:
    raise ImportError(
        'Missing CatBoost. Run: pip install catboost'
    ) from e


RANDOM_STATE = 20260817
N_SPLITS = 5
PRIMARY_METRIC = "AUROC"
N_JOBS = 6                 
RANDOM_SEARCH_N_ITER = 40   
SEARCH_VERBOSE = 2
RETURN_TRAIN_SCORE = True
CONTINUE_ON_ERROR = True

LABEL_COL = "intracranial_stent"

LABEL_PATH = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Train_Origin', 'Interal_Train_label.xlsx')
)

VAL_LABEL_PATH = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Val_Origin', 'Interal_Val_label.xlsx')
)

RESULT_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Result', 'Merge')
)

OUTPUT_ROOT = RESULT_ROOT / "Hyperparameter_Tuning_5Fold_Interal_train_Merge"
MODEL_ROOT = RESULT_ROOT / "Model_Merge"
VAL_OUTPUT_ROOT = RESULT_ROOT / "Interal_train_training_Val_Merge"
VAL_PRED_ROOT = VAL_OUTPUT_ROOT / "Predictions"


TRAIN_MERGE_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Origin', 'train', 'Merge_Final')
)

VAL_MERGE_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Data', 'Z-score_p-value_Pearson_LASSO_Data', 'Interal', 'Origin', 'val', 'Merge')
)

DATASETS = {
    "Merge": {
        "WholeROI-Rad_MaxROI-Rad": TRAIN_MERGE_ROOT
        / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad.csv",

        "WholeROI-Rad_MaxROI-Rad_Clinical": TRAIN_MERGE_ROOT
        / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_Clinical.csv",

        "WholeROI-Rad_MaxROI-Rad_PeriROI-Rad": TRAIN_MERGE_ROOT
        / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv",

        "WholeROI-Rad_MaxROI-Rad_PeriROI-Rad_Clinical": TRAIN_MERGE_ROOT
        / "Interal_Train_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad_Clinical.csv",
    },
}


VAL_DATASETS = {
    "Merge": {
        "WholeROI-Rad_MaxROI-Rad": VAL_MERGE_ROOT
        / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad.csv",

        "WholeROI-Rad_MaxROI-Rad_Clinical": VAL_MERGE_ROOT
        / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_Clinical.csv",

        "WholeROI-Rad_MaxROI-Rad_PeriROI-Rad": VAL_MERGE_ROOT
        / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv",

        "WholeROI-Rad_MaxROI-Rad_PeriROI-Rad_Clinical": VAL_MERGE_ROOT
        / "Interal_Val_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad_Clinical.csv",
    },
}


def safe_name(text: str) -> str:
    
    text = re.sub(r'[<>:"/\\|?*]+', "_", str(text))
    text = text.replace(" ", "_")
    return text.strip("._")


def json_safe(value):
    
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if hasattr(value, "get_params"):
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def params_to_dataframe(params: dict, column_name="value") -> pd.DataFrame:
    rows = []
    for k, v in params.items():
        vv = json_safe(v)
        if isinstance(vv, (list, dict)):
            vv = json.dumps(vv, ensure_ascii=False)
        rows.append({"parameter": k, column_name: vv})
    return pd.DataFrame(rows).sort_values("parameter").reset_index(drop=True)


def search_space_to_dataframe(search_space: dict) -> pd.DataFrame:
    rows = []
    for key, values in search_space.items():
        if not isinstance(values, (list, tuple, np.ndarray)):
            values = [values]
        values_list = [json_safe(v) for v in list(values)]
        rows.append(
            {
                "parameter": key,
                "n_candidates": len(values_list),
                "candidate_values": json.dumps(values_list, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows).sort_values("parameter").reset_index(drop=True)


def count_grid_combinations(search_space: dict) -> int:
    try:
        return len(list(ParameterGrid(search_space)))
    except Exception:
        return -1


def select_best_index(cv_results: dict) -> int:
    
    auc = np.asarray(cv_results["mean_test_AUROC"], dtype=float)
    ap = np.asarray(cv_results["mean_test_AUPRC"], dtype=float)
    auc_std = np.asarray(cv_results["std_test_AUROC"], dtype=float)

    auc = np.where(np.isfinite(auc), auc, -np.inf)
    ap = np.where(np.isfinite(ap), ap, -np.inf)
    auc_std = np.where(np.isfinite(auc_std), auc_std, np.inf)

    order = np.lexsort((auc_std, -ap, -auc))
    return int(order[0])


def load_label_table(label_path: Path) -> pd.DataFrame:
    if not label_path.exists():
        raise FileNotFoundError(f'Label file is missing: {label_path}')

    df = pd.read_excel(label_path)
    if df.shape[1] < 2:
        raise ValueError('Label file has too few columns.')

    id_col = df.columns[0]
    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Label file does not contain the target column '{LABEL_COL}'. Available columns: {list(df.columns)}"
        )

    out = df[[id_col, LABEL_COL]].copy()
    out.columns = ["ID", LABEL_COL]
    out["ID"] = out["ID"].astype(str).str.strip()
    out[LABEL_COL] = pd.to_numeric(out[LABEL_COL], errors="raise")

    if out["ID"].isna().any() or (out["ID"] == "").any():
        raise ValueError('Label file contains empty IDs.')
    if out["ID"].duplicated().any():
        dup = out.loc[out["ID"].duplicated(keep=False), "ID"].tolist()[:20]
        raise ValueError(f'Label file contains duplicate IDs; examples: {dup}')

    unique_y = set(out[LABEL_COL].dropna().astype(int).unique().tolist())
    if unique_y != {0, 1}:
        raise ValueError(
            f"'{LABEL_COL}' must be strictly 0 or 1; current unique values: {sorted(unique_y)}"
        )

    out[LABEL_COL] = out[LABEL_COL].astype(int)
    return out.reset_index(drop=True)


def load_feature_table(feature_path: Path, label_master: pd.DataFrame):
    if not feature_path.exists():
        raise FileNotFoundError(f'Feature file is missing: {feature_path}')

    feat = pd.read_csv(feature_path)
    if feat.shape[1] < 2:
        raise ValueError(
            f'Feature file needs ID and at least one feature; shape={feat.shape}'
        )

    id_col = feat.columns[0]
    feat = feat.rename(columns={id_col: "ID"}).copy()
    feat["ID"] = feat["ID"].astype(str).str.strip()

    if feat["ID"].isna().any() or (feat["ID"] == "").any():
        raise ValueError('Feature file contains empty IDs.')
    if feat["ID"].duplicated().any():
        dup = feat.loc[feat["ID"].duplicated(keep=False), "ID"].tolist()[:20]
        raise ValueError(f'Feature file contains duplicate IDs; examples: {dup}')

    feature_cols = [c for c in feat.columns if c != "ID"]
    if len(feature_cols) == 0:
        raise ValueError('No features remain after LASSO; the classifier cannot be trained.')

    feat[feature_cols] = feat[feature_cols].apply(pd.to_numeric, errors="raise")

    values = feat[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad_count = int((~np.isfinite(values)).sum())
        raise ValueError(f'Features contain NaN or Inf; count: {bad_count} nonfinite values.')

    label_ids = set(label_master["ID"])
    feat_ids = set(feat["ID"])
    missing = sorted(label_ids - feat_ids)
    extra = sorted(feat_ids - label_ids)
    if missing or extra:
        raise ValueError(
            f'ID sets differ. Missing IDs from the labels={len(missing)}, extra feature table IDs={len(extra)}。 missing examples={missing[:5]}, extra examples={extra[:5]}'
        )

    merged = label_master.merge(
        feat,
        on="ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    X = merged[feature_cols].to_numpy(dtype=np.float64)
    y = merged[LABEL_COL].to_numpy(dtype=int)
    ids = merged["ID"].to_numpy(dtype=str)

    stds = np.std(X, axis=0, ddof=0)
    zero_var_cols = [feature_cols[i] for i in np.where(stds == 0)[0]]
    if zero_var_cols:
        raise ValueError(
            f'Found {len(zero_var_cols)} zero-variance features; examples: {zero_var_cols[:10]}'
        )

    audit = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "positive_rate": float((y == 1).mean()),
        "missing_values": int(np.isnan(X).sum()),
        "infinite_values": int(np.isinf(X).sum()),
        "duplicate_ids": int(pd.Series(ids).duplicated().sum()),
    }
    return X, y, ids, feature_cols, audit


def build_fixed_cv(label_master: pd.DataFrame):
    
    y = label_master[LABEL_COL].to_numpy(dtype=int)
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    cv_splits = []
    fold_assignment = np.full(len(label_master), -1, dtype=int)

    dummy_X = np.zeros((len(label_master), 1), dtype=np.float32)
    for fold_idx, (train_idx, val_idx) in enumerate(
        splitter.split(dummy_X, y), start=1
    ):
        cv_splits.append((train_idx, val_idx))
        fold_assignment[val_idx] = fold_idx

    if np.any(fold_assignment < 1):
        raise RuntimeError('Could not generate cross-validation fold assignments.')

    fold_df = label_master[["ID", LABEL_COL]].copy()
    fold_df["fold"] = fold_assignment
    return cv_splits, fold_df


SCORING = {
    "AUROC": "roc_auc",
    "AUPRC": "average_precision",
    "Accuracy": "accuracy",
    "BalancedAccuracy": "balanced_accuracy",
    "F1": "f1",
    "Sensitivity": make_scorer(recall_score, pos_label=1, zero_division=0),
    "Specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
}

N_BOOTSTRAP_CI = 5000
CI_CONFIDENCE_LEVEL = 0.95
CI_RANDOM_STATE = 20260903


def _percentile_ci(values, confidence_level=CI_CONFIDENCE_LEVEL):
    
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    alpha = 1.0 - confidence_level
    q_low = 100.0 * alpha / 2.0
    q_high = 100.0 * (1.0 - alpha / 2.0)

    lower, upper = np.percentile(
        values,
        [q_low, q_high],
    )

    return float(lower), float(upper)


def _stable_bootstrap_seed(out_file: Path):
    
    import hashlib

    text = (
        str(out_file.resolve())
        + f"|{CI_RANDOM_STATE}"
    )

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).digest()

    seed_offset = int.from_bytes(
        digest[:4],
        byteorder="little",
        signed=False,
    )

    return int(
        (CI_RANDOM_STATE + seed_offset)
        % (2**32 - 1)
    )


def _stratified_bootstrap_all_oof_metrics(
    y_true,
    y_pred,
    y_score,
    n_bootstrap=N_BOOTSTRAP_CI,
    random_state=CI_RANDOM_STATE,
    confidence_level=CI_CONFIDENCE_LEVEL,
):
    
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if not (
        len(y_true)
        == len(y_pred)
        == len(y_score)
    ):
        raise ValueError(
            'y_true, y_pred, and y_score lengths differ.'
        )

    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError(
            'Bootstrap 95% CIs require ground-truth labels containing both 0 and 1.'
        )

    if set(np.unique(y_pred).tolist()) - {0, 1}:
        raise ValueError(
            'OOF_pred must be strictly binary.'
        )

    if not np.isfinite(y_score).all():
        raise ValueError(
            'OOF_score contains NaN or Inf.'
        )

    pos_idx = np.flatnonzero(
        y_true == 1
    )
    neg_idx = np.flatnonzero(
        y_true == 0
    )

    if (
        len(pos_idx) == 0
        or len(neg_idx) == 0
    ):
        raise ValueError(
            'Bootstrap 95% CIs require both positive and negative cases.'
        )

    rng = np.random.default_rng(
        random_state
    )

    metric_names = [
        "OOF_pooled_AUROC",
        "OOF_pooled_AUPRC",
        "OOF_pooled_Accuracy",
        "OOF_pooled_BalancedAccuracy",
        "OOF_pooled_F1",
        "OOF_pooled_Sensitivity",
        "OOF_pooled_Specificity",
    ]

    boot = {
        name: np.empty(
            n_bootstrap,
            dtype=float,
        )
        for name in metric_names
    }

    for b in range(n_bootstrap):

        sampled_pos = rng.choice(
            pos_idx,
            size=len(pos_idx),
            replace=True,
        )

        sampled_neg = rng.choice(
            neg_idx,
            size=len(neg_idx),
            replace=True,
        )

        idx = np.concatenate(
            [
                sampled_pos,
                sampled_neg,
            ]
        )

        yb = y_true[idx]
        pb = y_pred[idx]
        sb = y_score[idx]

        boot[
            "OOF_pooled_AUROC"
        ][b] = roc_auc_score(
            yb,
            sb,
        )

        boot[
            "OOF_pooled_AUPRC"
        ][b] = average_precision_score(
            yb,
            sb,
        )

        boot[
            "OOF_pooled_Accuracy"
        ][b] = accuracy_score(
            yb,
            pb,
        )

        boot[
            "OOF_pooled_BalancedAccuracy"
        ][b] = balanced_accuracy_score(
            yb,
            pb,
        )

        boot[
            "OOF_pooled_F1"
        ][b] = f1_score(
            yb,
            pb,
            zero_division=0,
        )

        boot[
            "OOF_pooled_Sensitivity"
        ][b] = recall_score(
            yb,
            pb,
            pos_label=1,
            zero_division=0,
        )

        boot[
            "OOF_pooled_Specificity"
        ][b] = recall_score(
            yb,
            pb,
            pos_label=0,
            zero_division=0,
        )

    ci_map = {}

    for metric_name in metric_names:
        ci_map[metric_name] = _percentile_ci(
            boot[metric_name],
            confidence_level=confidence_level,
        )

    return ci_map


def _add_bootstrap_ci_to_metric_dict(
    metrics,
    y_true,
    y_pred,
    y_score,
    random_state,
):
    
    ci_map = _stratified_bootstrap_all_oof_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        n_bootstrap=N_BOOTSTRAP_CI,
        random_state=random_state,
        confidence_level=CI_CONFIDENCE_LEVEL,
    )

    for metric_name, (
        lower,
        upper,
    ) in ci_map.items():

        metrics[
            f"{metric_name}_95CI_Lower"
        ] = float(lower)

        metrics[
            f"{metric_name}_95CI_Upper"
        ] = float(upper)

        metrics[
            f"{metric_name}_95CI"
        ] = (
            f"{lower:.4f}-{upper:.4f}"
        )

    return metrics


def _compute_midrank(x):
    
    x = np.asarray(
        x,
        dtype=float,
    )

    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)

    midrank_sorted = np.empty(
        n,
        dtype=float,
    )

    i = 0

    while i < n:
        j = i

        while (
            j < n
            and sorted_x[j] == sorted_x[i]
        ):
            j += 1

        midrank_sorted[i:j] = (
            0.5 * (i + j - 1)
            + 1.0
        )

        i = j

    midrank = np.empty(
        n,
        dtype=float,
    )

    midrank[order] = midrank_sorted

    return midrank


def _delong_auc_components(
    y_true,
    y_score,
):
    
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    y_score = np.asarray(
        y_score,
        dtype=float,
    )

    if set(
        np.unique(y_true).tolist()
    ) != {0, 1}:
        raise ValueError(
            'Paired DeLong requires both 0 and 1 in the ground-truth labels.'
        )

    if not np.isfinite(
        y_score
    ).all():
        raise ValueError(
            'Paired DeLong scores contain NaN or Inf.'
        )

    pos_scores = y_score[
        y_true == 1
    ]

    neg_scores = y_score[
        y_true == 0
    ]

    m = len(pos_scores)
    n = len(neg_scores)

    if (
        m < 2
        or n < 2
    ):
        raise ValueError(
            'Paired DeLong requires at least two positive and two negative cases.'
        )

    predictions = np.concatenate(
        [
            pos_scores,
            neg_scores,
        ]
    )

    tx = _compute_midrank(
        pos_scores
    )

    ty = _compute_midrank(
        neg_scores
    )

    tz = _compute_midrank(
        predictions
    )

    auc = (
        tz[:m].sum() / m
        - (m + 1.0) / 2.0
    ) / n

    v01 = (
        tz[:m] - tx
    ) / n

    v10 = (
        1.0
        - (tz[m:] - ty) / m
    )

    return (
        float(auc),
        np.asarray(v01, dtype=float),
        np.asarray(v10, dtype=float),
    )


def paired_delong_test(
    y_true,
    score_model_a,
    score_model_b,
):
    
    from statistics import NormalDist

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    score_model_a = np.asarray(
        score_model_a,
        dtype=float,
    )

    score_model_b = np.asarray(
        score_model_b,
        dtype=float,
    )

    if not (
        len(y_true)
        == len(score_model_a)
        == len(score_model_b)
    ):
        raise ValueError(
            "Paired DeLong requires equal lengths for both models' scores and the ground-truth labels."
        )

    auc_a, v01_a, v10_a = _delong_auc_components(
        y_true,
        score_model_a,
    )

    auc_b, v01_b, v10_b = _delong_auc_components(
        y_true,
        score_model_b,
    )

    m = len(v01_a)
    n = len(v10_a)

    diff_v01 = (
        v01_a - v01_b
    )

    diff_v10 = (
        v10_a - v10_b
    )

    variance_diff = (
        np.var(
            diff_v01,
            ddof=1,
        ) / m
        +
        np.var(
            diff_v10,
            ddof=1,
        ) / n
    )

    variance_diff = max(
        float(variance_diff),
        0.0,
    )

    auc_diff = float(
        auc_a - auc_b
    )

    if variance_diff == 0.0:
        if np.isclose(
            auc_diff,
            0.0,
        ):
            z_stat = 0.0
            p_value = 1.0
        else:
            z_stat = (
                np.inf
                if auc_diff > 0
                else -np.inf
            )
            p_value = 0.0
    else:
        se_diff = np.sqrt(
            variance_diff
        )

        z_stat = (
            auc_diff
            / se_diff
        )

        p_value = (
            2.0
            * (
                1.0
                - NormalDist().cdf(
                    abs(z_stat)
                )
            )
        )

    se_difference = float(
        np.sqrt(
            variance_diff
        )
    )

    return {
        "AUROC_model_A":
            float(auc_a),

        "AUROC_model_B":
            float(auc_b),

        "AUROC_difference_A_minus_B":
            auc_diff,

        "SE_difference":
            se_difference,

        "z_statistic":
            float(z_stat),

        "p_value_two_sided":
            float(p_value),
    }


def paired_delong_from_oof_files(
    oof_file_model_a,
    oof_file_model_b,
    model_a_name="Model_A",
    model_b_name="Model_B",
    output_csv=None,
):
    
    df_a = pd.read_csv(
        oof_file_model_a
    )

    df_b = pd.read_csv(
        oof_file_model_b
    )

    required_cols = {
        "ID",
        LABEL_COL,
        "OOF_score",
    }

    for name, df in [
        (model_a_name, df_a),
        (model_b_name, df_b),
    ]:
        missing = (
            required_cols
            - set(df.columns)
        )

        if missing:
            raise ValueError(
                f'{name} OOF file is missing the column: {sorted(missing)}'
            )

        if df["ID"].duplicated().any():
            raise ValueError(
                f'{name} OOF file contains duplicate IDs.'
            )

    a = df_a[
        [
            "ID",
            LABEL_COL,
            "OOF_score",
        ]
    ].copy()

    a = a.rename(
        columns={
            LABEL_COL: "y_a",
            "OOF_score": "score_a",
        }
    )

    b = df_b[
        [
            "ID",
            LABEL_COL,
            "OOF_score",
        ]
    ].copy()

    b = b.rename(
        columns={
            LABEL_COL: "y_b",
            "OOF_score": "score_b",
        }
    )

    merged = a.merge(
        b,
        on="ID",
        how="inner",
        validate="one_to_one",
    )

    if (
        len(merged) != len(a)
        or len(merged) != len(b)
    ):
        raise ValueError(
            'Patient ID sets differ between the two model OOF files.'
        )

    if not np.array_equal(
        merged["y_a"].to_numpy(dtype=int),
        merged["y_b"].to_numpy(dtype=int),
    ):
        raise ValueError(
            'Ground-truth labels differ between the two model OOF files.'
        )

    result = paired_delong_test(
        y_true=merged[
            "y_a"
        ].to_numpy(dtype=int),

        score_model_a=merged[
            "score_a"
        ].to_numpy(dtype=float),

        score_model_b=merged[
            "score_b"
        ].to_numpy(dtype=float),
    )

    result = {
        "model_A":
            model_a_name,

        "model_B":
            model_b_name,

        "n_patients":
            int(len(merged)),

        **result,
    }

    if output_csv is not None:
        pd.DataFrame(
            [result]
        ).to_csv(
            output_csv,
            index=False,
            encoding="utf-8-sig",
        )

    return result


def compute_pooled_oof_metrics(
    best_estimator,
    X,
    y,
    ids,
    cv_splits,
    out_file: Path,
):
    oof_score = np.full(
        len(y),
        np.nan,
        dtype=float,
    )

    oof_pred = np.full(
        len(y),
        -1,
        dtype=int,
    )

    oof_fold = np.full(
        len(y),
        -1,
        dtype=int,
    )

    for fold_idx, (
        train_idx,
        val_idx,
    ) in enumerate(
        cv_splits,
        start=1,
    ):
        estimator = clone(
            best_estimator
        )

        estimator.fit(
            X[train_idx],
            y[train_idx],
        )

        if hasattr(
            estimator,
            "predict_proba",
        ):
            score = np.asarray(
                estimator.predict_proba(
                    X[val_idx]
                )
            )[:, 1]

        elif hasattr(
            estimator,
            "decision_function",
        ):
            score = np.asarray(
                estimator.decision_function(
                    X[val_idx]
                )
            ).ravel()

        else:
            score = np.asarray(
                estimator.predict(
                    X[val_idx]
                ),
                dtype=float,
            ).ravel()

        pred = np.asarray(
            estimator.predict(
                X[val_idx]
            ),
            dtype=int,
        ).ravel()

        oof_score[
            val_idx
        ] = score

        oof_pred[
            val_idx
        ] = pred

        oof_fold[
            val_idx
        ] = fold_idx

    if (
        not np.isfinite(
            oof_score
        ).all()
        or np.any(
            oof_pred < 0
        )
        or np.any(
            oof_fold < 1
        )
    ):
        raise RuntimeError(
            'Pooled out-of-fold predictions contain NaN, Inf, or unassigned samples.'
        )

    pd.DataFrame(
        {
            "ID":
                ids,

            LABEL_COL:
                y,

            "fold":
                oof_fold,

            "OOF_score":
                oof_score,

            "OOF_pred":
                oof_pred,
        }
    ).to_csv(
        out_file,
        index=False,
        encoding="utf-8-sig",
    )

    metrics = {
        "OOF_pooled_AUROC":
            float(
                roc_auc_score(
                    y,
                    oof_score,
                )
            ),

        "OOF_pooled_AUPRC":
            float(
                average_precision_score(
                    y,
                    oof_score,
                )
            ),

        "OOF_pooled_Accuracy":
            float(
                accuracy_score(
                    y,
                    oof_pred,
                )
            ),

        "OOF_pooled_BalancedAccuracy":
            float(
                balanced_accuracy_score(
                    y,
                    oof_pred,
                )
            ),

        "OOF_pooled_F1":
            float(
                f1_score(
                    y,
                    oof_pred,
                    zero_division=0,
                )
            ),

        "OOF_pooled_Sensitivity":
            float(
                recall_score(
                    y,
                    oof_pred,
                    pos_label=1,
                    zero_division=0,
                )
            ),

        "OOF_pooled_Specificity":
            float(
                recall_score(
                    y,
                    oof_pred,
                    pos_label=0,
                    zero_division=0,
                )
            ),
    }

    bootstrap_seed = _stable_bootstrap_seed(
        out_file
    )

    metrics = _add_bootstrap_ci_to_metric_dict(
        metrics=metrics,
        y_true=y,
        y_pred=oof_pred,
        y_score=oof_score,
        random_state=bootstrap_seed,
    )

    return metrics


def load_validation_feature_table(
    val_path: Path,
    val_label_master: pd.DataFrame,
    train_feature_cols,
    dataset_name: str,
    lambda_name: str,
):
    
    if not val_path.exists():
        raise FileNotFoundError(f'Validation feature file is missing: {val_path}')

    val_df = pd.read_csv(val_path)
    if val_df.shape[1] < 2:
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: requires ID and at least one feature; shape={val_df.shape}'
        )

    first_col = val_df.columns[0]
    if first_col != "ID":
        val_df = val_df.rename(columns={first_col: "ID"}).copy()

    if val_df.columns.duplicated().any():
        dup = pd.Series(val_df.columns[val_df.columns.duplicated()]).drop_duplicates().tolist()[:20]
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: duplicate column names found; examples: {dup}'
        )

    if val_df["ID"].isna().any():
        n_missing_id = int(val_df["ID"].isna().sum())
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: IDs include {n_missing_id} missing values.'
        )
    val_df["ID"] = val_df["ID"].astype(str).str.strip()
    if (val_df["ID"] == "").any():
        raise ValueError(f'Val | {dataset_name} | {lambda_name}: empty IDs found.')
    if val_df["ID"].duplicated().any():
        dup = val_df.loc[val_df["ID"].duplicated(keep=False), "ID"].tolist()[:20]
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: duplicate IDs found; examples: {dup}'
        )

    train_feature_cols = list(train_feature_cols)
    val_feature_cols = [c for c in val_df.columns if c != "ID"]

    missing_features = sorted(set(train_feature_cols) - set(val_feature_cols))
    extra_features = sorted(set(val_feature_cols) - set(train_feature_cols))
    if missing_features or extra_features or len(val_feature_cols) != len(train_feature_cols):
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: feature set differs from training.\nTraining p={len(train_feature_cols)}, Val p={len(val_feature_cols)}\nmissing={len(missing_features)} examples={missing_features[:10]}\nextra={len(extra_features)} examples={extra_features[:10]}\nVal file={val_path}'
        )

    val_df = val_df[["ID"] + train_feature_cols].copy()
    val_df[train_feature_cols] = val_df[train_feature_cols].apply(
        pd.to_numeric, errors="raise"
    )

    matrix = val_df[train_feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        bad = int((~np.isfinite(matrix)).sum())
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: features contain {bad} NaN or Inf values.'
        )

    label_ids = set(val_label_master["ID"])
    feat_ids = set(val_df["ID"])
    missing_ids = sorted(label_ids - feat_ids)
    extra_ids = sorted(feat_ids - label_ids)
    if missing_ids or extra_ids:
        raise ValueError(
            f'Val | {dataset_name} | {lambda_name}: ID set differs from the validation labels. Label IDs missing from features={len(missing_ids)}, extra features={len(extra_ids)}; missing examples={missing_ids[:5]}, extra examples={extra_ids[:5]}'
        )

    merged = val_label_master.merge(
        val_df,
        on="ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    X_val = merged[train_feature_cols].to_numpy(dtype=np.float64)
    y_val = merged[LABEL_COL].to_numpy(dtype=int)
    ids_val = merged["ID"].to_numpy(dtype=str)

    audit = {
        "dataset": dataset_name,
        "lambda": lambda_name,
        "n_features": len(train_feature_cols),
        "n_val": len(y_val),
        "n_val_positive": int((y_val == 1).sum()),
        "n_val_negative": int((y_val == 0).sum()),
        "val_feature_file": str(val_path),
        "val_label_file": str(VAL_LABEL_PATH),
    }
    return X_val, y_val, ids_val, audit


def continuous_score(estimator, X):
    
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X))
        if proba.ndim != 2:
            raise RuntimeError(f'Unexpected predict_proba shape: {proba.shape}')
        classes = np.asarray(estimator.classes_)
        idx = np.where(classes == 1)[0]
        if len(idx) != 1:
            raise RuntimeError(f'Could not uniquely find positive class 1 in classes_: {classes}')
        score = proba[:, int(idx[0])].astype(float)
        return score, "predict_proba", score.copy()

    if hasattr(estimator, "decision_function"):
        score = np.asarray(estimator.decision_function(X), dtype=float)
        if score.ndim == 2:
            classes = np.asarray(estimator.classes_)
            idx = np.where(classes == 1)[0]
            if len(idx) != 1:
                raise RuntimeError(f'Could not uniquely find positive class 1 in classes_: {classes}')
            score = score[:, int(idx[0])]
        return score.ravel(), "decision_function", np.full(len(X), np.nan)

    raise RuntimeError(
        f'{type(estimator).__name__} has neither predict_proba nor decision_function.'
    )


def calculate_validation_metrics(y_true, y_pred, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError(
            f'Validation must contain both classes, 0 and 1; current={np.unique(y_true).tolist()}'
        )
    if set(np.unique(y_pred).tolist()) - {0, 1}:
        raise ValueError(
            f'Validation predicted classes must be 0 or 1; current={np.unique(y_pred).tolist()}'
        )
    if not np.isfinite(y_score).all():
        raise ValueError('Validation y_score contains NaN or Inf.')

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    sensitivity = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    specificity = recall_score(
        y_true, y_pred, pos_label=0, zero_division=0
    )
    ppv = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan

    return {
        "AUROC": float(roc_auc_score(y_true, y_score)),
        "AUPRC": float(average_precision_score(y_true, y_score)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "Precision_PPV": float(ppv),
        "NPV": float(npv) if np.isfinite(npv) else np.nan,
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "positive_rate": float((y_true == 1).mean()),
        "predicted_positive": int((y_pred == 1).sum()),
        "predicted_negative": int((y_pred == 0).sum()),
        "predicted_positive_rate": float((y_pred == 1).mean()),
    }


def add_validation_bootstrap_ci(
    metrics,
    y_true,
    y_pred,
    y_score,
    seed_path: Path,
):
    
    ci_map = _stratified_bootstrap_all_oof_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        n_bootstrap=N_BOOTSTRAP_CI,
        random_state=_stable_bootstrap_seed(seed_path),
        confidence_level=CI_CONFIDENCE_LEVEL,
    )

    mapping = {
        "AUROC": "OOF_pooled_AUROC",
        "AUPRC": "OOF_pooled_AUPRC",
        "Accuracy": "OOF_pooled_Accuracy",
        "BalancedAccuracy": "OOF_pooled_BalancedAccuracy",
        "F1": "OOF_pooled_F1",
        "Sensitivity": "OOF_pooled_Sensitivity",
        "Specificity": "OOF_pooled_Specificity",
    }

    out = dict(metrics)
    for val_name, source_name in mapping.items():
        lower, upper = ci_map[source_name]
        out[f"{val_name}_95CI_Lower"] = float(lower)
        out[f"{val_name}_95CI_Upper"] = float(upper)
        out[f"{val_name}_95CI"] = f"{lower:.4f}-{upper:.4f}"
    return out


def make_validation_prediction_dataframe(
    ids,
    y_true,
    y_pred,
    y_score,
    y_probability,
    score_type,
):
    return pd.DataFrame(
        {
            "ID": np.asarray(ids, dtype=str),
            "y_true": np.asarray(y_true, dtype=int),
            "y_pred": np.asarray(y_pred, dtype=int),
            "y_score": np.asarray(y_score, dtype=float),
            "y_probability": np.asarray(y_probability, dtype=float),
            "score_type": score_type,
        }
    )


def save_final_model_bundle(
    estimator,
    model_path: Path,
    feature_cols,
    dataset_name,
    lambda_name,
    model_key,
    spec,
    best_params,
    train_feature_path,
):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "estimator": estimator,
        "dataset": dataset_name,
        "lambda": lambda_name,
        "model_key": model_key,
        "model": spec["display_name"],
        "model_family": spec["family"],
        "feature_names": list(feature_cols),
        "label_col": LABEL_COL,
        "random_state": RANDOM_STATE,
        "training_mode": "FULL_TRAIN_SINGLE_FIT_AFTER_5FOLD_TUNING",
        "best_search_params": json_safe(best_params),
        "train_feature_file": str(train_feature_path),
        "train_label_file": str(LABEL_PATH),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "lightgbm_version": lightgbm.__version__,
        "catboost_version": catboost.__version__,
    }
    dump(bundle, model_path, compress=3)

    metadata = {k: v for k, v in bundle.items() if k != "estimator"}
    with open(
        model_path.parent / "training_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    pd.DataFrame(
        [
            {"parameter": k, "value": json_safe(v)}
            for k, v in best_params.items()
        ]
    ).to_csv(
        model_path.parent / "best_search_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )

def build_model_specs():

    ada_signature = inspect.signature(AdaBoostClassifier).parameters

    adaboost_has_estimator = "estimator" in ada_signature
    adaboost_has_algorithm = "algorithm" in ada_signature

    ada_tree = DecisionTreeClassifier(
        random_state=RANDOM_STATE
    )

    ada_extra_kwargs = {}
    if adaboost_has_algorithm:
        ada_extra_kwargs["algorithm"] = "SAMME"

    if adaboost_has_estimator:
        ada_model = AdaBoostClassifier(
            estimator=ada_tree,
            random_state=RANDOM_STATE,
            **ada_extra_kwargs,
        )
        ada_depth_key = "estimator__max_depth"

    else:
        ada_model = AdaBoostClassifier(
            base_estimator=ada_tree,
            random_state=RANDOM_STATE,
            **ada_extra_kwargs,
        )
        ada_depth_key = "base_estimator__max_depth"

    specs = {
        "01_Logistic_Regression": {
            "display_name": "Logistic Regression",
            "family": "Linear / regularized",
            "estimator": LogisticRegression(
                solver="liblinear",
                max_iter=20000,
                random_state=RANDOM_STATE,
            ),
            "search_method": "grid",
            "space": {
                 "C": np.logspace(-6, 4, 41).tolist(),
            },
        },
        "02_ElasticNet_Logistic_Regression": {
            "display_name": "Elastic-Net Logistic Regression",
            "family": "Linear / regularized",
            "estimator": LogisticRegression(
                solver="saga",
                penalty="elasticnet",
                max_iter=30000,
                tol=1e-4,
                random_state=RANDOM_STATE,
            ),
            "search_method": "grid",
            "space": {
                "C": np.logspace(-6, 4, 41).tolist(),
                "l1_ratio": [0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.35,0.4 ,0.45 , 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85, 0.90,0.95 ],
            },
        },
        "03_Linear_SVM": {
            "display_name": "Linear SVM",
            "family": "Kernel",
            "estimator": SVC(
                kernel="linear",
                probability=False,
                cache_size=2048,
                random_state=RANDOM_STATE,
            ),
            "search_method": "grid",
            "space": {
                "C": np.logspace(-6, 4, 41).tolist(),
            },
        },
        "04_RBF_SVM": {
            "display_name": "RBF SVM",
            "family": "Kernel",
            "estimator": SVC(
                kernel="rbf",
                probability=False,
                cache_size=2048,
                random_state=RANDOM_STATE,
            ),
            "search_method": "grid",
            "space": {
                "C": np.logspace(-6, 4, 41).tolist(),
                "gamma": (["scale", "auto"]+ np.logspace(-6, -1, 21).tolist()),
            },
        },
        "05_Random_Forest": {
            "display_name": "Random Forest",
            "family": "Tree ensemble",
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "search_method": "random",
            "space": {
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "criterion": ["gini", "entropy"],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_split": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_leaf": [1, 2,3, 4,5,6,7, 8],
                "max_features": ["sqrt", "log2", 0.4,0.6, 0.8],
                "bootstrap": [True, False],
            },
        },
        "06_Extra_Trees": {
            "display_name": "Extra Trees",
            "family": "Tree ensemble",
            "estimator": ExtraTreesClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            "search_method": "random",
            "space": {
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "criterion": ["gini", "entropy"],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_split": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_samples_leaf": [1, 2, 3, 4, 5, 6, 7, 8],
                "max_features": ["sqrt", "log2", 0.4,0.6, 0.8],
                "bootstrap": [False, True],
            },
        },
        "07_AdaBoost": {
            "display_name": "AdaBoost",
            "family": "Boosting",
            "estimator": ada_model,
            "search_method": "grid",
            "space": {
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
                ada_depth_key: [1, 2, 3, 4, 5],
            },
        },
        "08_XGBoost": {
            "display_name": "XGBoost",
            "family": "Boosting",
            "estimator": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            ),
            "search_method": "random",
            "space": {
                "n_estimators": [50, 100, 200, 400, 600, 800, 1000, 1200, 1500],
                "learning_rate": [0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
                "max_depth": [None,2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                "min_child_weight": [1, 3, 5, 10, 20],
                "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "gamma": [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
                "reg_alpha": [0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
                "reg_lambda": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            },
        },
        "09_LightGBM": {
            "display_name": "LightGBM",
            "family": "Boosting",
            "estimator": LGBMClassifier(
                objective="binary",
                random_state=RANDOM_STATE,
                n_jobs=1,
                subsample_freq=1,
                verbosity=-1,
            ),
            "search_method": "random",
            "space": {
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
        },
        "10_CatBoost": {
            "display_name": "CatBoost",
            "family": "Boosting",
            "estimator": CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=RANDOM_STATE,
                bootstrap_type="Bayesian",
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            ),
            "search_method": "random",
            "space": {
                "iterations": [50, 100, 150, 200, 300, 400, 600],
                "depth": [3, 4, 5, 6, 7],
                "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
                "l2_leaf_reg": [1, 3, 5, 10],
                "random_strength": [0.0, 0.5, 1.0, 2.0],
                "bagging_temperature": [0.0, 0.5, 1.0, 2.0],
            },
        },
        "11_KNN": {
            "display_name": "k-NN",
            "family": "Instance based",
            "estimator": KNeighborsClassifier(
                algorithm="auto",
                n_jobs=1,
            ),
            "search_method": "grid",
            "space": {
                "n_neighbors": list(range(1, 52, 2)),
                "weights": ["uniform", "distance"],
                "p": [1, 2],  
            },
        },
    }
    return specs


def make_search(estimator, spec, cv_splits):
    common_kwargs = dict(
        estimator=clone(estimator),
        scoring=SCORING,
        refit=select_best_index,
        cv=cv_splits,
        n_jobs=N_JOBS,
        verbose=SEARCH_VERBOSE,
        return_train_score=RETURN_TRAIN_SCORE,
        error_score="raise",
        pre_dispatch=N_JOBS,
    )

    if spec["search_method"] == "grid":
        return GridSearchCV(
            param_grid=spec["space"],
            **common_kwargs,
        )

    if spec["search_method"] == "random":
        total = count_grid_combinations(spec["space"])
        n_iter = RANDOM_SEARCH_N_ITER if total < 0 else min(RANDOM_SEARCH_N_ITER, total)
        return RandomizedSearchCV(
            param_distributions=spec["space"],
            n_iter=n_iter,
            random_state=RANDOM_STATE,
            **common_kwargs,
        )

    raise ValueError(f"Unknown search_method: {spec['search_method']}")


def save_one_search(
    search,
    spec,
    out_dir: Path,
    dataset_name: str,
    lambda_name: str,
    audit: dict,
    feature_path: Path,
    elapsed_sec: float,
    pooled_oof_metrics: dict,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file_stub = safe_name(spec["display_name"])

    initial_params_df = params_to_dataframe(
        spec["estimator"].get_params(deep=True),
        column_name="initial_value",
    )
    initial_params_df.to_csv(
        out_dir / f"{model_file_stub}__01_model_initial_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )

    space_df = search_space_to_dataframe(spec["space"])
    space_df.insert(0, "search_method", spec["search_method"])
    space_df.insert(1, "planned_random_iterations", RANDOM_SEARCH_N_ITER if spec["search_method"] == "random" else "ALL")
    space_df.to_csv(
        out_dir / f"{model_file_stub}__02_search_space.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cv_df = pd.DataFrame(search.cv_results_).copy()
    if "params" in cv_df.columns:
        cv_df["params_json"] = cv_df["params"].apply(
            lambda x: json.dumps(json_safe(x), ensure_ascii=False, sort_keys=True)
        )
        cv_df = cv_df.drop(columns=["params"])

    sort_cols = [c for c in ["rank_test_AUROC", "rank_test_AUPRC"] if c in cv_df.columns]
    if sort_cols:
        cv_df = cv_df.sort_values(sort_cols, ascending=True)

    cv_df.to_csv(
        out_dir / f"{model_file_stub}__03_all_cv_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_idx = int(search.best_index_)
    best_selected_params = search.cv_results_["params"][best_idx]

    best_row = {
        "dataset": dataset_name,
        "lambda": lambda_name,
        "model_family": spec["family"],
        "model": spec["display_name"],
        "search_method": spec["search_method"],
        "n_samples": audit["n_samples"],
        "n_features": audit["n_features"],
        "n_positive": audit["n_positive"],
        "n_negative": audit["n_negative"],
        "feature_file": str(feature_path),
        "best_index": best_idx,
        "elapsed_seconds": elapsed_sec,
    }

    for metric in SCORING.keys():
        mean_key = f"mean_test_{metric}"
        std_key = f"std_test_{metric}"
        train_mean_key = f"mean_train_{metric}"
        if mean_key in search.cv_results_:
            best_row[f"CV_mean_{metric}"] = float(search.cv_results_[mean_key][best_idx])
        if std_key in search.cv_results_:
            best_row[f"CV_std_{metric}"] = float(search.cv_results_[std_key][best_idx])
        if train_mean_key in search.cv_results_:
            best_row[f"CV_train_mean_{metric}"] = float(search.cv_results_[train_mean_key][best_idx])
    best_row.update(pooled_oof_metrics)

    for k, v in best_selected_params.items():
        best_row[f"best_param__{k}"] = json_safe(v)

    pd.DataFrame([best_row]).to_csv(
        out_dir / f"{model_file_stub}__04_best_search_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_full_params_df = params_to_dataframe(
        search.best_estimator_.get_params(deep=True),
        column_name="best_effective_value",
    )
    best_full_params_df.to_csv(
        out_dir / f"{model_file_stub}__05_best_full_parameters.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return best_row


def save_environment_info(out_root: Path):
    rows = [
        {"package": "Python", "version": platform.python_version()},
        {"package": "pandas", "version": pd.__version__},
        {"package": "numpy", "version": np.__version__},
        {"package": "scikit-learn", "version": sklearn.__version__},
        {"package": "xgboost", "version": xgboost.__version__},
        {"package": "lightgbm", "version": lightgbm.__version__},
        {"package": "catboost", "version": catboost.__version__},
        {"package": "platform", "version": platform.platform()},
    ]
    pd.DataFrame(rows).to_csv(
        out_root / "00_environment_versions.csv",
        index=False,
        encoding="utf-8-sig",
    )


def save_path_check(out_root: Path):
    rows = [
        {
            "type": "label",
            "cohort": "Train",
            "lambda": "",
            "dataset": "",
            "path": str(LABEL_PATH),
            "exists": LABEL_PATH.exists(),
        },
        {
            "type": "label",
            "cohort": "Val",
            "lambda": "",
            "dataset": "",
            "path": str(VAL_LABEL_PATH),
            "exists": VAL_LABEL_PATH.exists(),
        },
    ]

    for lambda_name, ds_map in DATASETS.items():
        for dataset_name, path in ds_map.items():
            rows.append(
                {
                    "type": "feature",
                    "cohort": "Train",
                    "lambda": lambda_name,
                    "dataset": dataset_name,
                    "path": str(path),
                    "exists": path.exists(),
                }
            )

    for lambda_name, ds_map in VAL_DATASETS.items():
        for dataset_name, path in ds_map.items():
            rows.append(
                {
                    "type": "feature",
                    "cohort": "Val",
                    "lambda": lambda_name,
                    "dataset": dataset_name,
                    "path": str(path),
                    "exists": path.exists(),
                }
            )

    path_df = pd.DataFrame(rows)
    path_df.to_csv(
        out_root / "00_path_check.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return path_df


def main():
    warnings.filterwarnings(
        "default",
        category=sklearn.exceptions.ConvergenceWarning,
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    VAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    VAL_PRED_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("Stage 1: Train fixed Stratified 5-fold hyperparameter tuning")
    print("Stage 2: refit each tuned model on 100% Train, save model, evaluate untouched Val")
    print(f"Tuning output : {OUTPUT_ROOT}")
    print(f"Model output  : {MODEL_ROOT}")
    print(f"Val output    : {VAL_OUTPUT_ROOT}")
    print(f"Primary metric: {PRIMARY_METRIC}")
    print(f"Random state  : {RANDOM_STATE}")
    print("=" * 110)

    save_environment_info(OUTPUT_ROOT)
    path_check_df = save_path_check(OUTPUT_ROOT)

    path_check_df.to_csv(
        VAL_OUTPUT_ROOT / "00_path_check.csv",
        index=False,
        encoding="utf-8-sig",
    )

    missing_paths = path_check_df.loc[
        ~path_check_df["exists"], "path"
    ].tolist()
    if missing_paths:
        print('\n[ERROR] The following input paths are missing:')
        for p in missing_paths:
            print("  -", p)
        raise FileNotFoundError(
            'Some training or validation input paths are invalid. See 00_path_check.csv.'
        )

    label_master = load_label_table(LABEL_PATH)
    val_label_master = load_label_table(VAL_LABEL_PATH)

    print(
        f"[LABEL] Train n={len(label_master)} "
        f"(+={(label_master[LABEL_COL] == 1).sum()}, "
        f"-={(label_master[LABEL_COL] == 0).sum()}); "
        f"Val n={len(val_label_master)} "
        f"(+={(val_label_master[LABEL_COL] == 1).sum()}, "
        f"-={(val_label_master[LABEL_COL] == 0).sum()})"
    )

    cv_splits, fold_df = build_fixed_cv(label_master)
    fold_df.to_csv(
        OUTPUT_ROOT / "00_fixed_stratified_5fold_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_balance = (
        fold_df.groupby("fold")[LABEL_COL]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={"sum": "n_positive", "mean": "positive_rate"})
    )
    fold_balance["n_negative"] = (
        fold_balance["count"] - fold_balance["n_positive"]
    )
    fold_balance.to_csv(
        OUTPUT_ROOT / "00_fixed_stratified_5fold_class_balance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    model_specs = build_model_specs()

    global_spaces = []
    for model_key, spec in model_specs.items():
        df = search_space_to_dataframe(spec["space"])
        df.insert(0, "model_key", model_key)
        df.insert(1, "model", spec["display_name"])
        df.insert(2, "family", spec["family"])
        df.insert(3, "search_method", spec["search_method"])
        df.insert(
            4,
            "total_finite_combinations",
            count_grid_combinations(spec["space"]),
        )
        global_spaces.append(df)
    pd.concat(global_spaces, ignore_index=True).to_csv(
        OUTPUT_ROOT / "00_all_model_search_spaces.csv",
        index=False,
        encoding="utf-8-sig",
    )

    audit_rows = []
    val_audit_rows = []
    summary_rows = []
    final_training_rows = []
    val_metric_rows = []
    error_rows = []
    final_error_rows = []

    total_dataset_count = sum(len(v) for v in DATASETS.values())
    dataset_counter = 0
    overall_start = time.time()

    for lambda_name, ds_map in DATASETS.items():
        for dataset_name, feature_path in ds_map.items():
            dataset_counter += 1
            val_feature_path = VAL_DATASETS[lambda_name][dataset_name]

            print("\n" + "#" * 110)
            print(
                f"Dataset {dataset_counter}/{total_dataset_count}: "
                f"{dataset_name} | {lambda_name}"
            )
            print(f"Train: {feature_path}")
            print(f"Val  : {val_feature_path}")
            print("#" * 110)

            dataset_out = (
                OUTPUT_ROOT
                / safe_name(dataset_name)
                / safe_name(lambda_name)
            )
            dataset_out.mkdir(parents=True, exist_ok=True)

            try:
                X, y, ids, feature_cols, audit = load_feature_table(
                    feature_path,
                    label_master,
                )
                audit_row = {
                    "dataset": dataset_name,
                    "lambda": lambda_name,
                    "feature_path": str(feature_path),
                    **audit,
                }
                audit_rows.append(audit_row)

                X_val, y_val, ids_val, val_audit = (
                    load_validation_feature_table(
                        val_path=val_feature_path,
                        val_label_master=val_label_master,
                        train_feature_cols=feature_cols,
                        dataset_name=dataset_name,
                        lambda_name=lambda_name,
                    )
                )
                val_audit_rows.append(val_audit)

                pd.DataFrame(
                    {
                        "feature_index": np.arange(
                            1, len(feature_cols) + 1
                        ),
                        "feature_name": feature_cols,
                    }
                ).to_csv(
                    dataset_out / "00_selected_feature_names.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

                print(
                    f"[DATA] Train n={audit['n_samples']}, "
                    f"p={audit['n_features']}, "
                    f"positive={audit['n_positive']}, "
                    f"negative={audit['n_negative']}; "
                    f"Val n={len(y_val)}, "
                    f"positive={(y_val == 1).sum()}, "
                    f"negative={(y_val == 0).sum()}"
                )

            except Exception as dataset_error:
                err = {
                    "dataset": dataset_name,
                    "lambda": lambda_name,
                    "model": "",
                    "stage": "dataset_loading_or_train_val_alignment",
                    "error_type": type(dataset_error).__name__,
                    "error_message": str(dataset_error),
                    "elapsed_seconds": np.nan,
                    "traceback": traceback.format_exc(),
                }
                error_rows.append(err)
                final_error_rows.append(err)
                print(
                    f"[DATASET ERROR] {dataset_name} | "
                    f"{lambda_name}: {dataset_error}"
                )
                if not CONTINUE_ON_ERROR:
                    raise
                continue

            for model_idx, (model_key, spec) in enumerate(
                model_specs.items(), start=1
            ):
                print("\n" + "-" * 110)
                print(
                    f"[{model_idx:02d}/11] {spec['display_name']} | "
                    f"{dataset_name} | {lambda_name}"
                )

                total_combinations = count_grid_combinations(
                    spec["space"]
                )
                if spec["search_method"] == "grid":
                    evaluated = total_combinations
                else:
                    evaluated = min(
                        RANDOM_SEARCH_N_ITER,
                        total_combinations,
                    )
                print(
                    f"Search={spec['search_method']}, "
                    f"candidate settings={evaluated}, "
                    f"5-fold fits≈{evaluated * N_SPLITS}"
                )

                model_out = dataset_out / safe_name(model_key)
                model_out.mkdir(parents=True, exist_ok=True)

                tune_start = time.time()
                try:
                    search = make_search(
                        spec["estimator"],
                        spec,
                        cv_splits,
                    )
                    search.fit(X, y)
                    tune_elapsed = time.time() - tune_start

                    pooled_oof_metrics = compute_pooled_oof_metrics(
                        best_estimator=search.best_estimator_,
                        X=X,
                        y=y,
                        ids=ids,
                        cv_splits=cv_splits,
                        out_file=model_out
                        / (
                            f"{safe_name(spec['display_name'])}"
                            f"__06_pooled_OOF_predictions.csv"
                        ),
                    )

                    best_row = save_one_search(
                        search=search,
                        spec=spec,
                        out_dir=model_out,
                        dataset_name=dataset_name,
                        lambda_name=lambda_name,
                        audit=audit,
                        feature_path=feature_path,
                        elapsed_sec=tune_elapsed,
                        pooled_oof_metrics=pooled_oof_metrics,
                    )
                    summary_rows.append(best_row)

                    auc = best_row.get("OOF_pooled_AUROC", np.nan)
                    ap = best_row.get("OOF_pooled_AUPRC", np.nan)
                    best_idx = int(search.best_index_)
                    best_params = dict(
                        search.cv_results_["params"][best_idx]
                    )

                    print(
                        f"[BEST pooled OOF] AUROC={auc:.4f}; "
                        f"AUPRC={ap:.4f}; "
                        f"tuning time={tune_elapsed / 60:.2f} min"
                    )
                    print(
                        "[PARAMS]",
                        json.dumps(
                            json_safe(best_params),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    )

                except Exception as model_error:
                    tune_elapsed = time.time() - tune_start
                    err = {
                        "dataset": dataset_name,
                        "lambda": lambda_name,
                        "model": spec["display_name"],
                        "stage": "model_search",
                        "error_type": type(model_error).__name__,
                        "error_message": str(model_error),
                        "elapsed_seconds": tune_elapsed,
                        "traceback": traceback.format_exc(),
                    }
                    error_rows.append(err)
                    print(
                        f"[MODEL SEARCH ERROR] "
                        f"{spec['display_name']}: {model_error}"
                    )
                    if not CONTINUE_ON_ERROR:
                        raise
                    continue

                final_start = time.time()
                try:
                    final_estimator = clone(spec["estimator"])
                    final_estimator.set_params(**best_params)

                    final_estimator.fit(X, y)
                    final_fit_seconds = time.time() - final_start

                    model_dir = (
                        MODEL_ROOT
                        / safe_name(lambda_name)
                        / safe_name(dataset_name)
                        / safe_name(model_key)
                    )
                    model_path = model_dir / "final_model.joblib"
                    save_final_model_bundle(
                        estimator=final_estimator,
                        model_path=model_path,
                        feature_cols=feature_cols,
                        dataset_name=dataset_name,
                        lambda_name=lambda_name,
                        model_key=model_key,
                        spec=spec,
                        best_params=best_params,
                        train_feature_path=feature_path,
                    )

                    val_pred = np.asarray(
                        final_estimator.predict(X_val),
                        dtype=int,
                    ).ravel()
                    val_score, val_score_type, val_prob = (
                        continuous_score(final_estimator, X_val)
                    )

                    val_pred_dir = (
                        VAL_PRED_ROOT
                        / safe_name(lambda_name)
                        / safe_name(dataset_name)
                    )
                    val_pred_dir.mkdir(
                        parents=True, exist_ok=True
                    )
                    val_pred_path = (
                        val_pred_dir
                        / (
                            f"{safe_name(model_key)}"
                            "__predictions.csv"
                        )
                    )

                    make_validation_prediction_dataframe(
                        ids=ids_val,
                        y_true=y_val,
                        y_pred=val_pred,
                        y_score=val_score,
                        y_probability=val_prob,
                        score_type=val_score_type,
                    ).to_csv(
                        val_pred_path,
                        index=False,
                        encoding="utf-8-sig",
                    )

                    val_metrics = calculate_validation_metrics(
                        y_true=y_val,
                        y_pred=val_pred,
                        y_score=val_score,
                    )
                    val_metrics = add_validation_bootstrap_ci(
                        metrics=val_metrics,
                        y_true=y_val,
                        y_pred=val_pred,
                        y_score=val_score,
                        seed_path=val_pred_path,
                    )

                    params_json = json.dumps(
                        json_safe(best_params),
                        ensure_ascii=False,
                        sort_keys=True,
                    )

                    final_training_rows.append(
                        {
                            "dataset": dataset_name,
                            "lambda": lambda_name,
                            "model_key": model_key,
                            "model": spec["display_name"],
                            "model_family": spec["family"],
                            "n_features": len(feature_cols),
                            "n_train": len(y),
                            "n_train_positive": int((y == 1).sum()),
                            "n_train_negative": int((y == 0).sum()),
                            "training_mode": (
                                "FULL_TRAIN_SINGLE_FIT_AFTER_5FOLD_TUNING"
                            ),
                            "final_fit_seconds": final_fit_seconds,
                            "best_params_json": params_json,
                            "model_file": str(model_path),
                            "train_feature_file": str(feature_path),
                            "train_label_file": str(LABEL_PATH),
                            "TUNING_CV_mean_AUROC": best_row.get(
                                "CV_mean_AUROC", np.nan
                            ),
                            "TUNING_CV_std_AUROC": best_row.get(
                                "CV_std_AUROC", np.nan
                            ),
                            "TUNING_OOF_pooled_AUROC": best_row.get(
                                "OOF_pooled_AUROC", np.nan
                            ),
                            "TUNING_OOF_pooled_AUPRC": best_row.get(
                                "OOF_pooled_AUPRC", np.nan
                            ),
                            "status": "SUCCESS",
                        }
                    )

                    val_metric_rows.append(
                        {
                            "cohort": "Val",
                            "dataset": dataset_name,
                            "lambda": lambda_name,
                            "model_key": model_key,
                            "model": spec["display_name"],
                            "model_family": spec["family"],
                            "n_features": len(feature_cols),
                            "n_train": len(y),
                            "n_val": len(y_val),
                            "score_type": val_score_type,
                            "best_params_json": params_json,
                            "model_file": str(model_path),
                            "prediction_file": str(val_pred_path),
                            "train_feature_file": str(feature_path),
                            "val_feature_file": str(val_feature_path),
                            "train_label_file": str(LABEL_PATH),
                            "val_label_file": str(VAL_LABEL_PATH),
                            "TUNING_CV_mean_AUROC": best_row.get(
                                "CV_mean_AUROC", np.nan
                            ),
                            "TUNING_CV_std_AUROC": best_row.get(
                                "CV_std_AUROC", np.nan
                            ),
                            "TUNING_OOF_pooled_AUROC": best_row.get(
                                "OOF_pooled_AUROC", np.nan
                            ),
                            "TUNING_OOF_pooled_AUPRC": best_row.get(
                                "OOF_pooled_AUPRC", np.nan
                            ),
                            **val_metrics,
                        }
                    )

                    print(
                        f"[VAL] AUROC={val_metrics['AUROC']:.4f} "
                        f"(95% CI {val_metrics['AUROC_95CI']}); "
                        f"AUPRC={val_metrics['AUPRC']:.4f}; "
                        f"Acc={val_metrics['Accuracy']:.4f}; "
                        f"BalAcc={val_metrics['BalancedAccuracy']:.4f}; "
                        f"Sens={val_metrics['Sensitivity']:.4f}; "
                        f"Spec={val_metrics['Specificity']:.4f}; "
                        f"MCC={val_metrics['MCC']:.4f}"
                    )
                    print(f"[MODEL SAVED] {model_path}")

                except Exception as final_error:
                    final_elapsed = time.time() - final_start
                    err = {
                        "dataset": dataset_name,
                        "lambda": lambda_name,
                        "model": spec["display_name"],
                        "stage": "full_train_fit_model_save_or_val_prediction",
                        "error_type": type(final_error).__name__,
                        "error_message": str(final_error),
                        "elapsed_seconds": final_elapsed,
                        "traceback": traceback.format_exc(),
                    }
                    final_error_rows.append(err)
                    print(
                        f"[FINAL/VAL ERROR] "
                        f"{spec['display_name']}: {final_error}"
                    )
                    if not CONTINUE_ON_ERROR:
                        raise

                if summary_rows:
                    summary_df = pd.DataFrame(summary_rows).sort_values(
                        [
                            "dataset",
                            "lambda",
                            "OOF_pooled_AUROC",
                            "OOF_pooled_AUPRC",
                        ],
                        ascending=[True, True, False, False],
                    )
                    summary_df.to_csv(
                        OUTPUT_ROOT
                        / "00_all_best_hyperparameters_and_pooled_OOF_metrics.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

                if final_training_rows:
                    pd.DataFrame(final_training_rows).to_csv(
                        MODEL_ROOT / "00_model_training_summary.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

                if val_metric_rows:
                    val_df = pd.DataFrame(val_metric_rows).sort_values(
                        ["dataset", "lambda", "AUROC", "AUPRC"],
                        ascending=[True, True, False, False],
                    )
                    val_df.to_csv(
                        VAL_OUTPUT_ROOT / "00_Val_metrics_summary.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

                if final_error_rows:
                    pd.DataFrame(final_error_rows).to_csv(
                        VAL_OUTPUT_ROOT / "00_errors.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )


            if audit_rows:
                pd.DataFrame(audit_rows).to_csv(
                    OUTPUT_ROOT / "00_data_audit.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
            if val_audit_rows:
                pd.DataFrame(val_audit_rows).to_csv(
                    VAL_OUTPUT_ROOT / "00_data_audit.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
            if error_rows:
                pd.DataFrame(error_rows).to_csv(
                    OUTPUT_ROOT / "00_errors.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

    overall_elapsed = time.time() - overall_start

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(
            [
                "dataset",
                "lambda",
                "OOF_pooled_AUROC",
                "OOF_pooled_AUPRC",
            ],
            ascending=[True, True, False, False],
        )
        summary_df.to_csv(
            OUTPUT_ROOT
            / "00_all_best_hyperparameters_and_pooled_OOF_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )

        ranking = summary_df.copy()
        ranking["AUROC_rank_within_dataset_lambda"] = (
            ranking.groupby(["dataset", "lambda"])[
                "OOF_pooled_AUROC"
            ]
            .rank(method="min", ascending=False)
            .astype(int)
        )
        ranking = ranking.sort_values(
            [
                "dataset",
                "lambda",
                "AUROC_rank_within_dataset_lambda",
                "OOF_pooled_AUPRC",
            ],
            ascending=[True, True, True, False],
        )
        ranking.to_csv(
            OUTPUT_ROOT / "00_model_ranking_by_dataset.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if val_metric_rows:
        val_df = pd.DataFrame(val_metric_rows).sort_values(
            ["dataset", "lambda", "AUROC", "AUPRC"],
            ascending=[True, True, False, False],
        )
        val_df.to_csv(
            VAL_OUTPUT_ROOT / "00_Val_metrics_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        val_rank = val_df.copy()
        val_rank["Val_AUROC_rank_within_dataset_lambda"] = (
            val_rank.groupby(["dataset", "lambda"])["AUROC"]
            .rank(method="min", ascending=False)
            .astype(int)
        )
        val_rank = val_rank.sort_values(
            [
                "dataset",
                "lambda",
                "Val_AUROC_rank_within_dataset_lambda",
                "AUPRC",
            ],
            ascending=[True, True, True, False],
        )
        val_rank.to_csv(
            VAL_OUTPUT_ROOT / "00_Val_model_ranking.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if not error_rows:
        pd.DataFrame(
            [{"status": "No tuning errors", "n_errors": 0}]
        ).to_csv(
            OUTPUT_ROOT / "00_errors.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if not final_error_rows:
        pd.DataFrame(
            [{"status": "No final-fit/Val errors", "n_errors": 0}]
        ).to_csv(
            VAL_OUTPUT_ROOT / "00_errors.csv",
            index=False,
            encoding="utf-8-sig",
        )

    expected_total = total_dataset_count * len(model_specs)
    run_info = pd.DataFrame(
        [
            {
                "status": (
                    "completed"
                    if len(summary_rows) == expected_total
                    and len(val_metric_rows) == expected_total
                    and not error_rows
                    and not final_error_rows
                    else "completed_with_errors"
                ),
                "random_state": RANDOM_STATE,
                "n_splits": N_SPLITS,
                "primary_metric": PRIMARY_METRIC,
                "n_models": len(model_specs),
                "n_dataset_lambda_combinations": total_dataset_count,
                "expected_model_combinations": expected_total,
                "successful_tuning_searches": len(summary_rows),
                "successful_full_train_models": len(
                    final_training_rows
                ),
                "successful_val_predictions": len(val_metric_rows),
                "tuning_errors": len(error_rows),
                "final_or_val_errors": len(final_error_rows),
                "random_search_n_iter": RANDOM_SEARCH_N_ITER,
                "n_jobs": N_JOBS,
                "bootstrap_ci_resamples": N_BOOTSTRAP_CI,
                "bootstrap_ci_confidence_level": (
                    CI_CONFIDENCE_LEVEL
                ),
                "total_elapsed_seconds": overall_elapsed,
                "total_elapsed_hours": overall_elapsed / 3600.0,
                "tuning_output_root": str(OUTPUT_ROOT),
                "model_root": str(MODEL_ROOT),
                "val_output_root": str(VAL_OUTPUT_ROOT),
                "protocol": (
                    "Train-only fixed Stratified 5-fold hyperparameter tuning; "
                    "best hyperparameters refitted once on 100% Train; "
                    "locked fitted model applied unchanged to Validation; "
                    "Validation never used for fitting, tuning, feature selection, "
                    "Z-score estimation, or threshold optimization."
                ),
            }
        ]
    )
    run_info.to_csv(
        RESULT_ROOT / "00_run_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 110)
    print('All tasks completed.')
    print(f"Train tuning successes : {len(summary_rows)} / {expected_total}")
    print(
        f"Full-Train model saves : "
        f"{len(final_training_rows)} / {expected_total}"
    )
    print(
        f"Val predictions        : "
        f"{len(val_metric_rows)} / {expected_total}"
    )
    print(f"Tuning errors          : {len(error_rows)}")
    print(f"Final/Val errors       : {len(final_error_rows)}")
    print(f'Total elapsed time: {overall_elapsed / 3600.0:.3f} h')
    print('\nPrimary outputs:')
    print(
        "  Tuning: "
        f"{OUTPUT_ROOT / '00_all_best_hyperparameters_and_pooled_OOF_metrics.csv'}"
    )
    print(f"  Models: {MODEL_ROOT}")
    print(
        "  Val:    "
        f"{VAL_OUTPUT_ROOT / '00_Val_metrics_summary.csv'}"
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
