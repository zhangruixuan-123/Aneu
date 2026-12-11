import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)



import hashlib
import json
import math
import os
import sys
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, r2_score



ID_COL = "ID"
LABEL_COL = "coil_diameter(mm)"

SPEC_MATCH_ATOL = 1e-8
TIE_TOL = 1e-12
CLINICAL_TOLERANCE_MM = 1.0

N_BOOTSTRAP_CI = 5000
CI_CONFIDENCE_LEVEL = 0.95
CI_RANDOM_STATE = 20260903

ENCODING = "utf-8-sig"
CONTINUE_ON_ERROR = True

MAPPING_KEYS = ("Upward", "Nearest", "Downward", "LTP")

RAW_METRIC_KEYS = (
    "Raw_MAE",
    "Raw_RMSE",
    "Raw_R2",
    "Raw_CCC",
)

MAPPED_METRIC_KEYS = (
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



MODEL_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Data', 'Result', 'Merge_Reg_\u03c4_Final_GPU', 'Model_Merge', 'WholeROI-Rad_MaxROI-Morp', 'R05_RBF_SVR')
)

METADATA_PATH = MODEL_DIR / "final_model_metadata.json"
MODEL_PATH = MODEL_DIR / "final_regression_model.joblib"

EXPECTED_DATASET = "WholeROI-Rad_MaxROI-Morp"
EXPECTED_MODEL_KEY = "R05_RBF_SVR"
EXPECTED_MODEL_NAME = "RBF-SVR"



DATA_TEST_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Data_Test')
)

LABEL_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b')
)

RESULT_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'diameter', 'Test_Result', 'Merge_Pre')
)



DATASETS = [
    {
        "name": "ExternalTest_Santai_Origin",
        "cohort": "ExternalTest_Santai",
        "variant": "Origin",
        "feature_path": (
            DATA_TEST_ROOT
            / "ExternalTest_Santai"
            / "Origin"
            / "WaibuTest_Santai_Origin_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "WaibuTest"
            / "Santai"
            / "WaibuTest_Santai_label.csv"
        ),
        "output_dir": RESULT_ROOT / "ExternalTest_Santai" / "Origin",
        "output_stem": "WaibuTest_Santai_Origin_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "ExternalTest_Santai_Pre",
        "cohort": "ExternalTest_Santai",
        "variant": "Pre",
        "feature_path": (
            DATA_TEST_ROOT
            / "ExternalTest_Santai"
            / "Pre"
            / "WaibuTest_Santai_Pre_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "WaibuTest"
            / "Santai"
            / "WaibuTest_Santai_label.csv"
        ),
        "output_dir": RESULT_ROOT / "ExternalTest_Santai" / "Pre",
        "output_stem": "WaibuTest_Santai_Pre_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "ExternalTest_Siyuan_Origin",
        "cohort": "ExternalTest_Siyuan",
        "variant": "Origin",
        "feature_path": (
            DATA_TEST_ROOT
            / "ExternalTest_Siyuan"
            / "Origin"
            / "WaibuTest_Siyuan_Origin_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "WaibuTest"
            / "Siyuan"
            / "WaibuTest_Siyuan_label.csv"
        ),
        "output_dir": RESULT_ROOT / "ExternalTest_Siyuan" / "Origin",
        "output_stem": "WaibuTest_Siyuan_Origin_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "ExternalTest_Siyuan_Pre",
        "cohort": "ExternalTest_Siyuan",
        "variant": "Pre",
        "feature_path": (
            DATA_TEST_ROOT
            / "ExternalTest_Siyuan"
            / "Pre"
            / "WaibuTest_Siyuan_Pre_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "WaibuTest"
            / "Siyuan"
            / "WaibuTest_Siyuan_label.csv"
        ),
        "output_dir": RESULT_ROOT / "ExternalTest_Siyuan" / "Pre",
        "output_stem": "WaibuTest_Siyuan_Pre_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "Interal_Test_Origin",
        "cohort": "Interal_Test",
        "variant": "Origin",
        "feature_path": (
            DATA_TEST_ROOT
            / "Interal_Test"
            / "Origin"
            / "Interal_Test_Origin_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "Interal"
            / "Test"
            / "Interal_Test_label.csv"
        ),
        "output_dir": RESULT_ROOT / "Interal_Test" / "Origin",
        "output_stem": "Interal_Test_Origin_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "Interal_Test_Pre",
        "cohort": "Interal_Test",
        "variant": "Pre",
        "feature_path": (
            DATA_TEST_ROOT
            / "Interal_Test"
            / "Pre"
            / "Interal_Test_Pre_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "Interal"
            / "Test"
            / "Interal_Test_label.csv"
        ),
        "output_dir": RESULT_ROOT / "Interal_Test" / "Pre",
        "output_stem": "Interal_Test_Pre_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "Qianzhan_Interal_Pre",
        "cohort": "Prospective",
        "variant": "Interal_Pre",
        "feature_path": (
            DATA_TEST_ROOT
            / "Prospective"
            / "Interal_Pre"
            / "Qianzhan_Interal_Pre_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "Qianzhan"
            / "Interal_Pre"
            / "Qianzhan_Interal_label.csv"
        ),
        "output_dir": RESULT_ROOT / "Prospective" / "Interal_Pre",
        "output_stem": "Qianzhan_Interal_Pre_WholeROI-Rad_MaxROI-Morp",
    },
    {
        "name": "Qianzhan_Santai_Pre",
        "cohort": "Prospective",
        "variant": "Santai_Pre",
        "feature_path": (
            DATA_TEST_ROOT
            / "Prospective"
            / "Santai_Pre"
            / "Qianzhan_Santai_Pre_WholeROI-Rad_MaxROI-Morp.csv"
        ),
        "label_path": (
            LABEL_ROOT
            / "Qianzhan"
            / "Santai_Pre"
            / "Qianzhan_Santai_Label.csv"
        ),
        "output_dir": RESULT_ROOT / "Prospective" / "Santai_Pre",
        "output_stem": "Qianzhan_Santai_Pre_WholeROI-Rad_MaxROI-Morp",
    },
]



def normalize_id(value):
    s = str(value).strip()
    if s.lower().endswith(".nii.gz"):
        s = s[:-7]
    elif s.lower().endswith(".nii"):
        s = s[:-4]
    return s.strip()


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


def atomic_write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding=ENCODING)
    os.replace(tmp, path)


def atomic_write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def atomic_write_npy(array, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, np.asarray(array), allow_pickle=False)
    os.replace(tmp, path)


def sha256_file(path):
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ensure_file(path, description):
    path = Path(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f'{description} does not exist or is not a file:\n{path}')


def resolve_column_by_stripped_name(columns, wanted):
    matches = [c for c in columns if str(c).strip() == wanted]
    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely match column '{wanted}'. Matches={matches}; all columns={list(columns)}"
        )
    return matches[0]



def load_locked_metadata():
    ensure_file(METADATA_PATH, "final_model_metadata.json")

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    required_fields = {
        "dataset",
        "model_key",
        "model",
        "family",
        "training_mode",
        "n_features",
        "feature_names",
        "best_params",
        "selected_LTP_tau",
        "Train_fixed_specification_catalog_mm",
    }
    missing = sorted(required_fields - set(metadata))
    if missing:
        raise ValueError(
            f'final_model_metadata.json is missing a required field: {missing}'
        )

    if str(metadata["dataset"]) != EXPECTED_DATASET:
        raise ValueError(
            f"metadata dataset={metadata['dataset']!r}, expected={EXPECTED_DATASET!r}"
        )
    if str(metadata["model_key"]) != EXPECTED_MODEL_KEY:
        raise ValueError(
            f"metadata model_key={metadata['model_key']!r}, expected={EXPECTED_MODEL_KEY!r}"
        )
    if str(metadata["model"]) != EXPECTED_MODEL_NAME:
        raise ValueError(
            f"metadata model={metadata['model']!r}, expected={EXPECTED_MODEL_NAME!r}"
        )

    feature_names = list(metadata["feature_names"])
    if len(feature_names) == 0:
        raise ValueError('metadata feature_names is empty.')
    if len(feature_names) != len(set(feature_names)):
        raise ValueError('metadata feature_names contains duplicates.')
    if int(metadata["n_features"]) != len(feature_names):
        raise ValueError(
            f"metadata n_features={metadata['n_features']}, feature_names count={len(feature_names)}"
        )

    specs = np.asarray(
        metadata["Train_fixed_specification_catalog_mm"],
        dtype=float,
    )
    if specs.ndim != 1 or len(specs) < 2:
        raise ValueError('The fixed training specification list must contain at least two values.')
    if not np.isfinite(specs).all():
        raise ValueError('The fixed training specification list contains NaN or Inf.')
    if not np.all(np.diff(specs) > 0):
        raise ValueError('The fixed training specification list must be strictly increasing.')

    selected_tau = float(metadata["selected_LTP_tau"])
    if (
        not np.isfinite(selected_tau)
        or selected_tau < 0.0
        or selected_tau > 1.0
    ):
        raise ValueError(
            f'selected_LTP_tau must be in [0,1]; current={selected_tau}'
        )

    return metadata, feature_names, specs, selected_tau


def validate_model_against_metadata(model, metadata, feature_names):
    if not hasattr(model, "predict"):
        raise TypeError('The loaded final model has no predict() method.')

    n_features_in = getattr(model, "n_features_in_", None)
    if (
        n_features_in is not None
        and int(n_features_in) != len(feature_names)
    ):
        raise ValueError(
            f'Model n_features_in_={n_features_in}, metadata feature count={len(feature_names)}'
        )

    params = model.get_params(deep=False) if hasattr(model, "get_params") else {}

    kernel = params.get("kernel", None)
    if kernel is not None and str(kernel).lower() != "rbf":
        raise ValueError(
            f'Final model kernel={kernel!r}; expected RBF.'
        )

    expected_params = dict(metadata.get("best_params", {}))
    for key, expected in expected_params.items():
        if key not in params:
            continue
        actual = params[key]
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if not np.isclose(
                float(actual),
                float(expected),
                atol=1e-12,
                rtol=1e-12,
            ):
                raise ValueError(
                    f'Model parameters disagree with metadata: {key}, model={actual}, metadata={expected}'
                )
        elif actual != expected:
            raise ValueError(
                f'Model parameters disagree with metadata: {key}, model={actual!r}, metadata={expected!r}'
            )


def load_locked_model(metadata, feature_names):
    ensure_file(
        MODEL_PATH,
        'Final trained model final_regression_model.joblib',
    )
    model = joblib.load(MODEL_PATH)
    validate_model_against_metadata(
        model,
        metadata,
        feature_names,
    )
    return model



def concordance_correlation_coefficient(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mean_true = float(np.mean(y_true))
    mean_pred = float(np.mean(y_pred))
    var_true = float(np.var(y_true, ddof=0))
    var_pred = float(np.var(y_pred, ddof=0))
    cov = float(
        np.mean(
            (y_true - mean_true)
            * (y_pred - mean_pred)
        )
    )

    denom = (
        var_true
        + var_pred
        + (mean_true - mean_pred) ** 2
    )

    if denom <= 0:
        return np.nan

    return float(2.0 * cov / denom)


def raw_regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    err = y_pred - y_true

    return {
        "Raw_MAE": float(np.mean(np.abs(err))),
        "Raw_RMSE": float(
            math.sqrt(np.mean(err ** 2))
        ),
        "Raw_R2": float(
            r2_score(y_true, y_pred)
        ),
        "Raw_CCC": float(
            concordance_correlation_coefficient(
                y_true,
                y_pred,
            )
        ),
    }


def values_to_spec_indices(values, specs):
    values = np.asarray(values, dtype=float)
    specs = np.asarray(specs, dtype=float)

    distance = np.abs(
        values[:, None] - specs[None, :]
    )
    idx = np.argmin(
        distance,
        axis=1,
    )

    matched = np.isclose(
        values,
        specs[idx],
        rtol=0.0,
        atol=SPEC_MATCH_ATOL,
    )

    if not np.all(matched):
        bad = values[~matched][:10]
        raise ValueError(
            f'Ground-truth labels contain diameters absent from the fixed training specification list; examples: {bad.tolist()}'
        )

    return idx.astype(int)


def nearest_projection(raw_pred, specs):
    raw_pred = np.asarray(
        raw_pred,
        dtype=float,
    ).ravel()
    specs = np.asarray(
        specs,
        dtype=float,
    ).ravel()

    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')

    dist = np.abs(
        raw_pred[:, None]
        - specs[None, :]
    )
    idx = np.argmin(
        dist,
        axis=1,
    ).astype(int)

    return specs[idx].astype(float), idx


def downward_projection(raw_pred, specs):
    raw_pred = np.asarray(
        raw_pred,
        dtype=float,
    ).ravel()
    specs = np.asarray(
        specs,
        dtype=float,
    ).ravel()

    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')

    if len(specs) < 1 or not np.all(
        np.diff(specs) > 0
    ):
        raise ValueError(
            'specs must be a strictly increasing list of specifications.'
        )

    idx = (
        np.searchsorted(
            specs,
            raw_pred,
            side="right",
        )
        - 1
    )

    idx = np.clip(
        idx,
        0,
        len(specs) - 1,
    ).astype(int)

    return specs[idx].astype(float), idx


def threshold_projection(raw_pred, specs, tau):
    raw_pred = np.asarray(
        raw_pred,
        dtype=float,
    ).ravel()

    specs = np.asarray(
        specs,
        dtype=float,
    ).ravel()

    tau = float(tau)

    if not np.isfinite(raw_pred).all():
        raise ValueError('raw_pred contains NaN or Inf.')

    if (
        not np.isfinite(tau)
        or tau < 0.0
        or tau > 1.0
    ):
        raise ValueError('tau must be in [0,1].')

    if len(specs) < 1 or not np.all(
        np.diff(specs) > 0
    ):
        raise ValueError(
            'specs must be a strictly increasing list of specifications.'
        )

    idx = np.empty(
        len(raw_pred),
        dtype=int,
    )

    low_mask = raw_pred <= specs[0]
    high_mask = raw_pred >= specs[-1]
    mid_mask = ~(low_mask | high_mask)

    idx[low_mask] = 0
    idx[high_mask] = len(specs) - 1

    if np.any(mid_mask):
        z = raw_pred[mid_mask]

        upper_idx = np.searchsorted(
            specs,
            z,
            side="right",
        )
        lower_idx = upper_idx - 1

        a = specs[lower_idx]
        b = specs[upper_idx]
        threshold = (
            a + tau * (b - a)
        )

        choose_upper = z > threshold

        idx[mid_mask] = np.where(
            choose_upper,
            upper_idx,
            lower_idx,
        )

    return (
        specs[idx].astype(float),
        idx.astype(int),
    )


def run_projection_self_tests():
    specs = np.array(
        [3.0, 4.0, 5.0, 6.0, 8.0],
        dtype=float,
    )
    z = np.array(
        [2.0, 3.0, 3.49, 3.50, 3.51, 5.72, 6.0, 7.9, 9.0]
    )

    n_pred, n_idx = nearest_projection(
        z,
        specs,
    )
    t05_pred, t05_idx = threshold_projection(
        z,
        specs,
        0.5,
    )

    if (
        not np.array_equal(n_idx, t05_idx)
        or not np.allclose(n_pred, t05_pred)
    ):
        raise AssertionError(
            'LTP(tau=0.5) must exactly match Nearest.'
        )

    d_pred, d_idx = downward_projection(
        z,
        specs,
    )
    t1_pred, t1_idx = threshold_projection(
        z,
        specs,
        1.0,
    )

    if (
        not np.array_equal(d_idx, t1_idx)
        or not np.allclose(d_pred, t1_pred)
    ):
        raise AssertionError(
            'LTP(tau=1) must exactly match Downward.'
        )


def mapped_metrics(y_true, y_pred_spec, specs):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )
    y_pred_spec = np.asarray(
        y_pred_spec,
        dtype=float,
    )

    true_idx = values_to_spec_indices(
        y_true,
        specs,
    )
    pred_idx = values_to_spec_indices(
        y_pred_spec,
        specs,
    )

    signed_error = (
        y_pred_spec - y_true
    )
    abs_error = np.abs(
        signed_error
    )

    over_error = np.maximum(
        signed_error,
        0.0,
    )
    under_error = np.maximum(
        -signed_error,
        0.0,
    )

    over_mask = (
        signed_error > SPEC_MATCH_ATOL
    )
    under_mask = (
        signed_error < -SPEC_MATCH_ATOL
    )

    mean_over = (
        float(
            np.mean(
                over_error[over_mask]
            )
        )
        if np.any(over_mask)
        else 0.0
    )

    mean_under = (
        float(
            np.mean(
                under_error[under_mask]
            )
        )
        if np.any(under_mask)
        else 0.0
    )

    over_excess = np.maximum(
        signed_error
        - CLINICAL_TOLERANCE_MM,
        0.0,
    )
    under_excess = np.maximum(
        -signed_error
        - CLINICAL_TOLERANCE_MM,
        0.0,
    )

    qwk = cohen_kappa_score(
        true_idx,
        pred_idx,
        weights="quadratic",
    )
    if not np.isfinite(qwk):
        qwk = -1.0

    return {
        "MAE": float(
            np.mean(abs_error)
        ),
        "RMSE": float(
            math.sqrt(
                np.mean(
                    np.square(
                        signed_error
                    )
                )
            )
        ),
        "R2": float(
            r2_score(
                y_true,
                y_pred_spec,
            )
        ),
        "CCC": float(
            concordance_correlation_coefficient(
                y_true,
                y_pred_spec,
            )
        ),
        "MedianAbsoluteError_mm": float(
            np.median(abs_error)
        ),
        "MeanSignedError_mm": float(
            np.mean(signed_error)
        ),
        "UnderestimateRate_lt_0mm": float(
            np.mean(under_mask)
        ),
        "OverestimateRate_gt_0mm": float(
            np.mean(over_mask)
        ),
        "MeanUnderestimationMagnitude_mm": (
            mean_under
        ),
        "MeanOverestimationMagnitude_mm": (
            mean_over
        ),
        "Accuracy": float(
            np.mean(
                abs_error <= SPEC_MATCH_ATOL
            )
        ),
        "ExactMatchRate": float(
            np.mean(
                abs_error <= SPEC_MATCH_ATOL
            )
        ),
        "ClinicalApproxMatchRate_le_1mm": float(
            np.mean(
                abs_error
                <= (
                    CLINICAL_TOLERANCE_MM
                    + SPEC_MATCH_ATOL
                )
            )
        ),
        "ExactOrUndersizingAgreementRate_le_1mm": float(
            np.mean(
                (
                    signed_error
                    >= (
                        -CLINICAL_TOLERANCE_MM
                        - SPEC_MATCH_ATOL
                    )
                )
                & (
                    signed_error
                    <= SPEC_MATCH_ATOL
                )
            )
        ),
        "MarkedUnderestimateRate_lt_minus1mm": float(
            np.mean(
                signed_error
                < (
                    -CLINICAL_TOLERANCE_MM
                    - SPEC_MATCH_ATOL
                )
            )
        ),
        "MarkedOverestimateRate_gt_plus1mm": float(
            np.mean(
                signed_error
                > (
                    CLINICAL_TOLERANCE_MM
                    + SPEC_MATCH_ATOL
                )
            )
        ),
        "UnderestimationExcessMAE_gt_1mm": float(
            np.mean(under_excess)
        ),
        "OverestimationExcessMAE_gt_1mm": float(
            np.mean(over_excess)
        ),
        "SpecificationRankMAE": float(
            np.mean(
                np.abs(
                    pred_idx - true_idx
                )
            )
        ),
        "QWK": float(qwk),
    }



def percentile_ci(
    values,
    confidence_level=CI_CONFIDENCE_LEVEL,
):
    values = np.asarray(
        values,
        dtype=float,
    )
    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        return np.nan, np.nan

    alpha = (
        1.0 - float(
            confidence_level
        )
    )

    lo, hi = np.percentile(
        values,
        [
            100.0 * alpha / 2.0,
            100.0 * (
                1.0 - alpha / 2.0
            ),
        ],
    )

    return float(lo), float(hi)


def make_paired_bootstrap_indices(
    n_samples,
    n_bootstrap=N_BOOTSTRAP_CI,
    seed=CI_RANDOM_STATE,
):
    if int(n_samples) < 2:
        raise ValueError(
            'Bootstrapping requires at least two patients.'
        )

    rng = np.random.default_rng(
        int(seed)
    )

    dtype = (
        np.int32
        if int(n_samples) < np.iinfo(np.int32).max
        else np.int64
    )

    return rng.integers(
        0,
        int(n_samples),
        size=(
            int(n_bootstrap),
            int(n_samples),
        ),
        dtype=dtype,
    )


def _safe_r2_vectorized(yb, pb):
    resid_ss = np.sum(
        (yb - pb) ** 2,
        axis=1,
    )

    ymean = np.mean(
        yb,
        axis=1,
        keepdims=True,
    )

    total_ss = np.sum(
        (yb - ymean) ** 2,
        axis=1,
    )

    out = np.full(
        len(yb),
        np.nan,
        dtype=float,
    )

    ok = total_ss > TIE_TOL

    out[ok] = (
        1.0
        - resid_ss[ok]
        / total_ss[ok]
    )

    return out


def _ccc_vectorized(yb, pb):
    my = np.mean(
        yb,
        axis=1,
    )
    mp = np.mean(
        pb,
        axis=1,
    )

    vy = np.mean(
        (yb - my[:, None]) ** 2,
        axis=1,
    )
    vp = np.mean(
        (pb - mp[:, None]) ** 2,
        axis=1,
    )

    cov = np.mean(
        (yb - my[:, None])
        * (pb - mp[:, None]),
        axis=1,
    )

    denom = (
        vy
        + vp
        + (my - mp) ** 2
    )

    out = np.full(
        len(yb),
        np.nan,
        dtype=float,
    )

    ok = denom > TIE_TOL

    out[ok] = (
        2.0
        * cov[ok]
        / denom[ok]
    )

    return out


def bootstrap_raw_metric_distributions(
    y_true,
    raw_pred,
    bootstrap_indices,
):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )
    raw_pred = np.asarray(
        raw_pred,
        dtype=float,
    )
    idx = np.asarray(
        bootstrap_indices
    )

    yb = y_true[idx]
    pb = raw_pred[idx]
    err = pb - yb

    return {
        "Raw_MAE": np.mean(
            np.abs(err),
            axis=1,
        ),
        "Raw_RMSE": np.sqrt(
            np.mean(
                err ** 2,
                axis=1,
            )
        ),
        "Raw_R2": _safe_r2_vectorized(
            yb,
            pb,
        ),
        "Raw_CCC": _ccc_vectorized(
            yb,
            pb,
        ),
    }


def bootstrap_mapped_metric_distributions(
    y_true,
    mapped_pred,
    specs,
    bootstrap_indices,
):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )
    mapped_pred = np.asarray(
        mapped_pred,
        dtype=float,
    )
    idx = np.asarray(
        bootstrap_indices
    )

    yb = y_true[idx]
    pb = mapped_pred[idx]

    err = pb - yb
    ae = np.abs(err)

    over = np.maximum(
        err,
        0.0,
    )
    under = np.maximum(
        -err,
        0.0,
    )

    over_mask = (
        err > SPEC_MATCH_ATOL
    )
    under_mask = (
        err < -SPEC_MATCH_ATOL
    )

    over_n = np.sum(
        over_mask,
        axis=1,
    )
    under_n = np.sum(
        under_mask,
        axis=1,
    )

    mean_over = np.divide(
        np.sum(
            over,
            axis=1,
        ),
        over_n,
        out=np.zeros(
            len(idx),
            dtype=float,
        ),
        where=over_n > 0,
    )

    mean_under = np.divide(
        np.sum(
            under,
            axis=1,
        ),
        under_n,
        out=np.zeros(
            len(idx),
            dtype=float,
        ),
        where=under_n > 0,
    )

    true_rank = values_to_spec_indices(
        y_true,
        specs,
    )

    pred_rank = values_to_spec_indices(
        mapped_pred,
        specs,
    )

    tr = true_rank[idx].astype(float)
    pr = pred_rank[idx].astype(float)
    rank_diff = pr - tr

    observed_rank_mse = np.mean(
        rank_diff ** 2,
        axis=1,
    )

    mt = np.mean(
        tr,
        axis=1,
    )
    mp = np.mean(
        pr,
        axis=1,
    )

    expected_rank_mse = (
        np.mean(
            tr ** 2,
            axis=1,
        )
        + np.mean(
            pr ** 2,
            axis=1,
        )
        - 2.0 * mt * mp
    )

    qwk = np.full(
        len(idx),
        -1.0,
        dtype=float,
    )

    ok = (
        expected_rank_mse > TIE_TOL
    )

    qwk[ok] = (
        1.0
        - observed_rank_mse[ok]
        / expected_rank_mse[ok]
    )

    exact = (
        ae <= SPEC_MATCH_ATOL
    )

    approx = (
        ae
        <= (
            CLINICAL_TOLERANCE_MM
            + SPEC_MATCH_ATOL
        )
    )

    conservative = (
        (
            err
            >= (
                -CLINICAL_TOLERANCE_MM
                - SPEC_MATCH_ATOL
            )
        )
        & (
            err <= SPEC_MATCH_ATOL
        )
    )

    return {
        "MAE": np.mean(
            ae,
            axis=1,
        ),
        "RMSE": np.sqrt(
            np.mean(
                err ** 2,
                axis=1,
            )
        ),
        "R2": _safe_r2_vectorized(
            yb,
            pb,
        ),
        "CCC": _ccc_vectorized(
            yb,
            pb,
        ),
        "MedianAbsoluteError_mm": np.median(
            ae,
            axis=1,
        ),
        "MeanSignedError_mm": np.mean(
            err,
            axis=1,
        ),
        "UnderestimateRate_lt_0mm": np.mean(
            under_mask,
            axis=1,
        ),
        "OverestimateRate_gt_0mm": np.mean(
            over_mask,
            axis=1,
        ),
        "MeanUnderestimationMagnitude_mm": mean_under,
        "MeanOverestimationMagnitude_mm": mean_over,
        "Accuracy": np.mean(
            exact,
            axis=1,
        ),
        "ExactMatchRate": np.mean(
            exact,
            axis=1,
        ),
        "ClinicalApproxMatchRate_le_1mm": np.mean(
            approx,
            axis=1,
        ),
        "ExactOrUndersizingAgreementRate_le_1mm": np.mean(
            conservative,
            axis=1,
        ),
        "MarkedUnderestimateRate_lt_minus1mm": np.mean(
            err
            < (
                -CLINICAL_TOLERANCE_MM
                - SPEC_MATCH_ATOL
            ),
            axis=1,
        ),
        "MarkedOverestimateRate_gt_plus1mm": np.mean(
            err
            > (
                CLINICAL_TOLERANCE_MM
                + SPEC_MATCH_ATOL
            ),
            axis=1,
        ),
        "UnderestimationExcessMAE_gt_1mm": np.mean(
            np.maximum(
                -err
                - CLINICAL_TOLERANCE_MM,
                0.0,
            ),
            axis=1,
        ),
        "OverestimationExcessMAE_gt_1mm": np.mean(
            np.maximum(
                err
                - CLINICAL_TOLERANCE_MM,
                0.0,
            ),
            axis=1,
        ),
        "SpecificationRankMAE": np.mean(
            np.abs(rank_diff),
            axis=1,
        ),
        "QWK": qwk,
    }


def add_percentile_ci_fields(
    summary,
    distributions,
    confidence_level=CI_CONFIDENCE_LEVEL,
):
    for metric_name, values in distributions.items():
        lo, hi = percentile_ci(
            values,
            confidence_level,
        )

        summary[
            f"{metric_name}_95CI_Lower"
        ] = lo

        summary[
            f"{metric_name}_95CI_Upper"
        ] = hi

        summary[
            f"{metric_name}_95CI"
        ] = (
            f"{lo:.4f}-{hi:.4f}"
            if (
                np.isfinite(lo)
                and np.isfinite(hi)
            )
            else "NA"
        )

    return summary



MAPPING_CONFIG = {
    "Upward": {
        "projection_method": "threshold_projection_tau_0",
        "fixed_tau": 0.0,
    },
    "Nearest": {
        "projection_method": "threshold_projection_tau_0.5",
        "fixed_tau": 0.5,
    },
    "Downward": {
        "projection_method": "threshold_projection_tau_1",
        "fixed_tau": 1.0,
    },
    "LTP": {
        "projection_method": "learned_threshold_projection",
        "fixed_tau": None,
    },
}


def mapping_tau(
    mapping_key,
    selected_tau=None,
):
    if mapping_key not in MAPPING_CONFIG:
        raise ValueError(
            f'Unknown mapping_key: {mapping_key}'
        )

    fixed_tau = (
        MAPPING_CONFIG[
            mapping_key
        ]["fixed_tau"]
    )

    if fixed_tau is not None:
        return float(fixed_tau)

    if selected_tau is None:
        raise ValueError(
            'LTP requires selected_tau.'
        )

    return float(selected_tau)


def apply_mapping(
    mapping_key,
    raw_pred,
    specs,
    selected_tau=None,
):
    tau = mapping_tau(
        mapping_key,
        selected_tau,
    )

    return threshold_projection(
        raw_pred,
        specs,
        tau,
    )


def paired_mapping_difference_rows(
    dataset_name,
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
            da = np.asarray(
                bootstrap_distributions_by_mapping[a][metric],
                dtype=float,
            )
            db = np.asarray(
                bootstrap_distributions_by_mapping[b][metric],
                dtype=float,
            )

            diff = da - db
            lo, hi = percentile_ci(diff)

            point = (
                float(
                    point_metrics_by_mapping[a][metric]
                )
                - float(
                    point_metrics_by_mapping[b][metric]
                )
            )

            rows.append({
                "dataset": dataset_name,
                "model_key": EXPECTED_MODEL_KEY,
                "model": EXPECTED_MODEL_NAME,
                "mapping_A": a,
                "mapping_B": b,
                "metric": metric,
                "difference_A_minus_B": point,
                "difference_95CI_Lower": lo,
                "difference_95CI_Upper": hi,
                "difference_95CI": (
                    f"{lo:.4f}-{hi:.4f}"
                    if (
                        np.isfinite(lo)
                        and np.isfinite(hi)
                    )
                    else "NA"
                ),
                "ci_excludes_zero": bool(
                    np.isfinite(lo)
                    and np.isfinite(hi)
                    and (
                        lo > 0
                        or hi < 0
                    )
                ),
                "n_bootstrap": int(
                    N_BOOTSTRAP_CI
                ),
                "bootstrap_seed": int(
                    CI_RANDOM_STATE
                ),
            })

    return rows



def load_feature_only(
    feature_path,
    frozen_feature_names,
):
    ensure_file(
        feature_path,
        'Prediction feature CSV',
    )

    feat = pd.read_csv(
        feature_path,
        low_memory=False,
    )

    if feat.shape[1] < 2:
        raise ValueError(
            f'Feature file needs ID and at least one feature; shape={feat.shape}'
        )

    if feat.columns.duplicated().any():
        dup = pd.Series(
            feat.columns[
                feat.columns.duplicated()
            ]
        ).unique().tolist()

        raise ValueError(
            f'Feature file contains duplicate column names; examples: {dup[:20]}'
        )

    first_col = feat.columns[0]
    feat = feat.rename(
        columns={
            first_col: ID_COL
        }
    ).copy()

    forbidden_cols = {
        LABEL_COL,
        "GradeDiameter",
    }

    leaked = [
        c
        for c in feat.columns
        if str(c).strip() in forbidden_cols
    ]

    if leaked:
        raise ValueError(
            f'Feature CSV contains label or outcome columns forbidden as inputs: {leaked}'
        )

    feat[ID_COL] = (
        feat[ID_COL]
        .astype(str)
        .str.strip()
    )

    feat["_match_id"] = (
        feat[ID_COL]
        .map(normalize_id)
    )

    if feat["_match_id"].eq("").any():
        raise ValueError(
            f'Feature file contains empty IDs: {feature_path}'
        )

    if feat["_match_id"].duplicated().any():
        dup = feat.loc[
            feat["_match_id"].duplicated(
                keep=False
            ),
            "_match_id",
        ].tolist()[:20]

        raise ValueError(
            f'Feature file contains duplicate IDs; examples: {dup}'
        )

    frozen_feature_names = list(
        frozen_feature_names
    )

    target_feature_cols = [
        c
        for c in feat.columns
        if c not in {
            ID_COL,
            "_match_id",
        }
    ]

    missing_features = sorted(
        set(frozen_feature_names)
        - set(target_feature_cols)
    )

    extra_features = sorted(
        set(target_feature_cols)
        - set(frozen_feature_names)
    )

    if (
        missing_features
        or extra_features
        or len(target_feature_cols)
        != len(frozen_feature_names)
    ):
        raise ValueError(
            f'Prediction features differ from the final model feature set. Model p={len(frozen_feature_names)}, target p={len(target_feature_cols)}; missing={missing_features[:20]}; extra={extra_features[:20]}; file={feature_path}'
        )

    feat[frozen_feature_names] = (
        feat[frozen_feature_names]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
    )

    X = feat[
        frozen_feature_names
    ].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X).all():
        bad_count = int(
            (
                ~np.isfinite(X)
            ).sum()
        )

        bad_cols = [
            frozen_feature_names[i]
            for i in np.where(
                ~np.isfinite(X).all(
                    axis=0
                )
            )[0]
        ]

        raise ValueError(
            f'Prediction features contain NaN, Inf, or nonnumeric values; count={bad_count} entries; example columns={bad_cols[:20]}'
        )

    ids = feat[
        ID_COL
    ].to_numpy(
        dtype=str
    )

    match_ids = feat[
        "_match_id"
    ].to_numpy(
        dtype=str
    )

    audit = {
        "n_samples": int(
            X.shape[0]
        ),
        "n_features": int(
            X.shape[1]
        ),
        "missing_values": int(
            np.isnan(X).sum()
        ),
        "infinite_values": int(
            np.isinf(X).sum()
        ),
        "duplicate_ids": int(
            pd.Series(ids)
            .duplicated()
            .sum()
        ),
        "feature_names_match_model_metadata": True,
        "feature_order_for_prediction": (
            "frozen Train/model metadata order"
        ),
    }

    return (
        X,
        ids,
        match_ids,
        audit,
    )


def load_labels_with_train_specs(
    label_path,
    specs,
):
    ensure_file(
        label_path,
        'Evaluation label CSV',
    )

    df = pd.read_csv(
        label_path,
        low_memory=False,
    )

    if df.shape[1] < 2:
        raise ValueError(
            'The label file must contain ID and coil_diameter(mm).'
        )

    if df.columns.duplicated().any():
        dup = pd.Series(
            df.columns[
                df.columns.duplicated()
            ]
        ).unique().tolist()

        raise ValueError(
            f'The label file contains duplicate column names; examples: {dup[:20]}'
        )

    id_source = resolve_column_by_stripped_name(
        df.columns,
        ID_COL,
    )
    label_source = resolve_column_by_stripped_name(
        df.columns,
        LABEL_COL,
    )

    out = df[
        [
            id_source,
            label_source,
        ]
    ].copy()

    out.columns = [
        ID_COL,
        LABEL_COL,
    ]

    out[ID_COL] = (
        out[ID_COL]
        .astype(str)
        .str.strip()
    )

    out["_match_id"] = (
        out[ID_COL]
        .map(normalize_id)
    )

    if out["_match_id"].eq("").any():
        raise ValueError(
            'The label file contains empty IDs.'
        )

    if out["_match_id"].duplicated().any():
        dup = out.loc[
            out["_match_id"].duplicated(
                keep=False
            ),
            "_match_id",
        ].tolist()[:20]

        raise ValueError(
            f'The label file contains duplicate IDs; examples: {dup}'
        )

    y = pd.to_numeric(
        out[LABEL_COL],
        errors="coerce",
    ).replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    )

    if y.isna().any():
        bad = out.loc[
            y.isna(),
            ID_COL,
        ].tolist()[:20]

        raise ValueError(
            f'{LABEL_COL} has missing, nonnumeric, or infinite values; example IDs: {bad}'
        )

    if (y <= 0).any():
        raise ValueError(
            'coil_diameter(mm) must be positive.'
        )

    out[LABEL_COL] = (
        y.astype(float)
    )

    specs = np.asarray(
        specs,
        dtype=float,
    )

    unseen = [
        float(v)
        for v in np.sort(
            out[LABEL_COL].unique()
        )
        if not np.any(
            np.isclose(
                specs,
                float(v),
                atol=SPEC_MATCH_ATOL,
                rtol=0.0,
            )
        )
    ]

    if unseen:
        raise ValueError(
            'Test, external, or prospective labels include diameters absent from the training specification list: '
            + ", ".join(
                f"{v:g}"
                for v in unseen
            )
        )

    out["true_spec_rank"] = (
        values_to_spec_indices(
            out[LABEL_COL].to_numpy(
                dtype=float
            ),
            specs,
        )
    )

    return out.reset_index(
        drop=True
    )


def align_labels_to_prediction_order(
    labels,
    match_ids,
):
    match_ids = np.asarray(
        match_ids,
        dtype=str,
    )

    lookup = labels.set_index(
        "_match_id",
        drop=False,
    )

    missing = sorted(
        set(match_ids)
        - set(lookup.index)
    )

    extra = sorted(
        set(lookup.index)
        - set(match_ids)
    )

    if missing or extra:
        raise ValueError(
            f'Prediction IDs and label IDs differ: missing_label={len(missing)}, extra_label={len(extra)}, missing_examples={missing[:5]}, extra_examples={extra[:5]}'
        )

    aligned = lookup.loc[
        match_ids
    ]

    y_true = aligned[
        LABEL_COL
    ].to_numpy(
        dtype=float
    )

    true_idx = aligned[
        "true_spec_rank"
    ].to_numpy(
        dtype=int
    )

    return (
        y_true,
        true_idx,
    )



def build_unlabeled_prediction_df(
    ids,
    match_ids,
    raw_pred,
    specs,
    selected_tau,
):
    upward_pred, upward_idx = (
        threshold_projection(
            raw_pred,
            specs,
            0.0,
        )
    )

    nearest_pred, nearest_idx = (
        threshold_projection(
            raw_pred,
            specs,
            0.5,
        )
    )

    downward_pred, downward_idx = (
        threshold_projection(
            raw_pred,
            specs,
            1.0,
        )
    )

    ltp_pred, ltp_idx = (
        threshold_projection(
            raw_pred,
            specs,
            selected_tau,
        )
    )

    return pd.DataFrame({
        ID_COL: np.asarray(
            ids,
            dtype=str,
        ),
        "_match_id": np.asarray(
            match_ids,
            dtype=str,
        ),
        "raw_continuous_prediction_mm": np.asarray(
            raw_pred,
            dtype=float,
        ),

        "Upward_predicted_spec_rank": upward_idx,
        "Upward_prediction_mm": upward_pred,

        "Nearest_predicted_spec_rank": nearest_idx,
        "Nearest_prediction_mm": nearest_pred,

        "Downward_predicted_spec_rank": downward_idx,
        "Downward_prediction_mm": downward_pred,

        "LTP_predicted_spec_rank": ltp_idx,
        "LTP_prediction_mm": ltp_pred,

        "selected_LTP_tau": float(
            selected_tau
        ),
    })


def append_labels_errors_and_flags(
    df,
    y_true,
    true_idx,
):
    out = df.copy()

    y_true = np.asarray(
        y_true,
        dtype=float,
    )
    true_idx = np.asarray(
        true_idx,
        dtype=int,
    )

    out["true_coil_diameter_mm"] = y_true
    out["true_spec_rank"] = true_idx

    raw_err = (
        out[
            "raw_continuous_prediction_mm"
        ].to_numpy(
            dtype=float
        )
        - y_true
    )

    out["raw_signed_error_mm"] = raw_err
    out["raw_absolute_error_mm"] = (
        np.abs(raw_err)
    )

    for mapping_key in MAPPING_KEYS:
        pred = out[
            f"{mapping_key}_prediction_mm"
        ].to_numpy(
            dtype=float
        )

        err = pred - y_true
        ae = np.abs(err)

        out[
            f"{mapping_key}_signed_error_mm"
        ] = err

        out[
            f"{mapping_key}_absolute_error_mm"
        ] = ae

        out[
            f"{mapping_key}_exact_match"
        ] = (
            ae <= SPEC_MATCH_ATOL
        )

        out[
            f"{mapping_key}_clinical_approx_match_le_1mm"
        ] = (
            ae
            <= (
                CLINICAL_TOLERANCE_MM
                + SPEC_MATCH_ATOL
            )
        )

        out[
            f"{mapping_key}_exact_or_undersizing_agreement_le_1mm"
        ] = (
            (
                err
                >= (
                    -CLINICAL_TOLERANCE_MM
                    - SPEC_MATCH_ATOL
                )
            )
            & (
                err <= SPEC_MATCH_ATOL
            )
        )

        out[
            f"{mapping_key}_marked_underestimate_lt_minus1mm"
        ] = (
            err
            < (
                -CLINICAL_TOLERANCE_MM
                - SPEC_MATCH_ATOL
            )
        )

        out[
            f"{mapping_key}_marked_overestimate_gt_plus1mm"
        ] = (
            err
            > (
                CLINICAL_TOLERANCE_MM
                + SPEC_MATCH_ATOL
            )
        )

        out[
            f"{mapping_key}_underestimate_any"
        ] = (
            err < -SPEC_MATCH_ATOL
        )

        out[
            f"{mapping_key}_overestimate_any"
        ] = (
            err > SPEC_MATCH_ATOL
        )

        out[
            f"{mapping_key}_underestimation_excess_gt_1mm"
        ] = np.maximum(
            -err
            - CLINICAL_TOLERANCE_MM,
            0.0,
        )

        out[
            f"{mapping_key}_overestimation_excess_gt_1mm"
        ] = np.maximum(
            err
            - CLINICAL_TOLERANCE_MM,
            0.0,
        )

    return out



def preflight(
    metadata,
    feature_names,
    specs,
    selected_tau,
):
    rows = []

    items = [
        (
            "metadata",
            "locked_final_metadata",
            METADATA_PATH,
        ),
        (
            "model",
            "locked_final_model",
            MODEL_PATH,
        ),
    ]

    for cfg in DATASETS:
        items.extend([
            (
                "feature",
                cfg["name"],
                cfg["feature_path"],
            ),
            (
                "label",
                cfg["name"],
                cfg["label_path"],
            ),
        ])

    for item_type, name, path in items:
        exists = (
            Path(path).exists()
            and Path(path).is_file()
        )

        rows.append({
            "type": item_type,
            "name": name,
            "path": str(path),
            "exists": bool(exists),
        })

        print(
            f"[{'OK' if exists else 'MISSING':7}] "
            f"{item_type:<8} | "
            f"{name:<30} | "
            f"{path}"
        )

    missing = [
        r
        for r in rows
        if not r["exists"]
    ]

    if missing:
        detail = "\n".join(
            f"- {r['type']} | {r['name']} | {r['path']}"
            for r in missing
        )

        raise FileNotFoundError(
            'Input validation found missing files:\n'
            + detail
        )

    if len(DATASETS) != 8:
        raise RuntimeError(
            f'Exactly eight evaluation datasets are required; current={len(DATASETS)}'
        )

    if int(
        metadata["n_features"]
    ) != len(
        feature_names
    ):
        raise RuntimeError(
            'Metadata feature-count validation failed.'
        )

    print(
        f"[MODEL LOCK] {metadata['model_key']} | "
        f"{metadata['model']} | "
        f"dataset={metadata['dataset']}"
    )
    print(
        f"[FEATURE LOCK] p={len(feature_names)}"
    )
    print(
        f"[SPEC LOCK] n={len(specs)} | "
        f"{specs.min():g}-{specs.max():g} mm"
    )
    print(
        f"[LTP LOCK] tau={selected_tau:g}"
    )
    print("[PREFLIGHT PASS]")

    return rows



def evaluate_one_dataset(
    cfg,
    model,
    metadata,
    feature_names,
    specs,
    selected_tau,
):
    print("\n" + "=" * 120)
    print(
        f"{cfg['name']} | "
        f"{cfg['cohort']} | "
        f"{cfg['variant']}"
    )
    print("=" * 120)
    print(
        f"Feature: {cfg['feature_path']}"
    )
    print(
        f"Label  : {cfg['label_path']}"
    )
    print(
        f"Output : {cfg['output_dir']}"
    )

    (
        X,
        ids,
        match_ids,
        feature_audit,
    ) = load_feature_only(
        cfg["feature_path"],
        feature_names,
    )

    raw_pred = np.asarray(
        model.predict(X),
        dtype=float,
    ).ravel()

    if len(raw_pred) != len(ids):
        raise RuntimeError(
            f'Model prediction count={len(raw_pred)}, sample count={len(ids)}。'
        )

    if not np.isfinite(
        raw_pred
    ).all():
        raise RuntimeError(
            'Continuous predictions from the final model contain NaN or Inf.'
        )

    unlabeled_df = (
        build_unlabeled_prediction_df(
            ids=ids,
            match_ids=match_ids,
            raw_pred=raw_pred,
            specs=specs,
            selected_tau=selected_tau,
        )
    )

    labels = load_labels_with_train_specs(
        cfg["label_path"],
        specs,
    )

    y_true, true_idx = (
        align_labels_to_prediction_order(
            labels,
            match_ids,
        )
    )

    labeled_df = (
        append_labels_errors_and_flags(
            unlabeled_df,
            y_true,
            true_idx,
        )
    )

    bootstrap_indices = (
        make_paired_bootstrap_indices(
            n_samples=len(y_true),
            n_bootstrap=N_BOOTSTRAP_CI,
            seed=CI_RANDOM_STATE,
        )
    )

    raw_point = raw_regression_metrics(
        y_true,
        raw_pred,
    )

    raw_boot = (
        bootstrap_raw_metric_distributions(
            y_true=y_true,
            raw_pred=raw_pred,
            bootstrap_indices=bootstrap_indices,
        )
    )

    raw_summary = {
        "cohort": cfg["cohort"],
        "variant": cfg["variant"],
        "evaluation_type": "locked_final_model",
        "dataset": cfg["name"],
        "model_key": metadata["model_key"],
        "model": metadata["model"],
        "family": metadata["family"],
        "n_evaluation": int(
            len(y_true)
        ),
        "n_features": int(
            len(feature_names)
        ),
        "selected_LTP_tau": float(
            selected_tau
        ),
        "model_file": str(
            MODEL_PATH
        ),
        "metadata_file": str(
            METADATA_PATH
        ),
        "feature_file": str(
            cfg["feature_path"]
        ),
        "label_file": str(
            cfg["label_path"]
        ),
        **raw_point,
    }

    add_percentile_ci_fields(
        raw_summary,
        raw_boot,
    )

    point_by_mapping = {}
    boot_by_mapping = {}
    mapping_rows = []

    for mapping_key in MAPPING_KEYS:
        tau_used = mapping_tau(
            mapping_key,
            (
                selected_tau
                if mapping_key == "LTP"
                else None
            ),
        )

        mapped_pred, mapped_idx = (
            apply_mapping(
                mapping_key,
                raw_pred,
                specs,
                (
                    selected_tau
                    if mapping_key == "LTP"
                    else None
                ),
            )
        )

        metrics = mapped_metrics(
            y_true,
            mapped_pred,
            specs,
        )

        mapped_boot = (
            bootstrap_mapped_metric_distributions(
                y_true=y_true,
                mapped_pred=mapped_pred,
                specs=specs,
                bootstrap_indices=bootstrap_indices,
            )
        )

        point_by_mapping[
            mapping_key
        ] = metrics

        boot_by_mapping[
            mapping_key
        ] = mapped_boot

        row = {
            "cohort": cfg["cohort"],
            "variant": cfg["variant"],
            "evaluation_type": "locked_final_model",
            "dataset": cfg["name"],
            "model_key": metadata["model_key"],
            "model": metadata["model"],
            "family": metadata["family"],
            "mapping": mapping_key,
            "projection_method": (
                MAPPING_CONFIG[
                    mapping_key
                ]["projection_method"]
            ),
            "n_evaluation": int(
                len(y_true)
            ),
            "n_features": int(
                len(feature_names)
            ),
            "selected_tau": float(
                tau_used
            ),
            "Train_selected_LTP_tau": float(
                selected_tau
            ),
            "model_file": str(
                MODEL_PATH
            ),
            "metadata_file": str(
                METADATA_PATH
            ),
            "feature_file": str(
                cfg["feature_path"]
            ),
            "label_file": str(
                cfg["label_path"]
            ),
            **raw_point,
            **metrics,
        }

        add_percentile_ci_fields(
            row,
            raw_boot,
        )
        add_percentile_ci_fields(
            row,
            mapped_boot,
        )

        mapping_rows.append(row)

    pair_rows = (
        paired_mapping_difference_rows(
            dataset_name=cfg["name"],
            point_metrics_by_mapping=point_by_mapping,
            bootstrap_distributions_by_mapping=boot_by_mapping,
        )
    )

    output_dir = Path(
        cfg["output_dir"]
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stem = cfg["output_stem"]

    unlabeled_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_predictions_UNLABELED_all_4mappings.csv"
        )
    )

    labeled_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_predictions_WITH_LABELS_and_errors_all_4mappings.csv"
        )
    )

    raw_metrics_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_raw_continuous_metrics_with_95CI.csv"
        )
    )

    mapping_metrics_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_four_mapping_metrics_with_95CI.csv"
        )
    )

    pair_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_paired_mapping_difference_bootstrap95CI.csv"
        )
    )

    bootstrap_path = (
        output_dir
        / (
            stem
            + "_bootstrap_patient_indices.npy"
        )
    )

    audit_path = (
        output_dir
        / (
            stem
            + "_R05_RBF_SVR_prediction_audit.json"
        )
    )

    atomic_write_csv(
        unlabeled_df.drop(
            columns=["_match_id"]
        ),
        unlabeled_path,
    )

    atomic_write_csv(
        labeled_df.drop(
            columns=["_match_id"]
        ),
        labeled_path,
    )

    atomic_write_csv(
        pd.DataFrame(
            [raw_summary]
        ),
        raw_metrics_path,
    )

    atomic_write_csv(
        pd.DataFrame(
            mapping_rows
        ),
        mapping_metrics_path,
    )

    atomic_write_csv(
        pd.DataFrame(
            pair_rows
        ),
        pair_path,
    )

    atomic_write_npy(
        bootstrap_indices,
        bootstrap_path,
    )

    ltp_metrics = point_by_mapping[
        "LTP"
    ]

    audit = {
        "dataset": cfg["name"],
        "cohort": cfg["cohort"],
        "variant": cfg["variant"],
        "status": "SUCCESS",
        "n_samples": int(
            len(y_true)
        ),
        "n_features": int(
            len(feature_names)
        ),
        "feature_audit": feature_audit,
        "feature_ID_label_ID_exact_match": True,
        "labels_aligned_by_normalized_ID": True,
        "labels_loaded_after_prediction_generation": True,
        "model_refit": False,
        "model_retuned": False,
        "LTP_retuned": False,
        "Zscore_redone": False,
        "pvalue_redone": False,
        "Pearson_redone": False,
        "LASSO_redone": False,
        "feature_order_frozen_from_metadata": True,
        "Train_specification_catalog_frozen": True,
        "Train_selected_LTP_tau_frozen": True,
        "selected_LTP_tau": float(
            selected_tau
        ),
        "Train_fixed_specification_catalog_mm": (
            specs.tolist()
        ),
        "feature_names": list(
            feature_names
        ),
        "model_sha256": sha256_file(
            MODEL_PATH
        ),
        "metadata_sha256": sha256_file(
            METADATA_PATH
        ),
        "feature_sha256": sha256_file(
            cfg["feature_path"]
        ),
        "label_sha256": sha256_file(
            cfg["label_path"]
        ),
        "prediction_with_labels_sha256": (
            sha256_file(
                labeled_path
            )
        ),
        "bootstrap_replicates": int(
            N_BOOTSTRAP_CI
        ),
        "bootstrap_seed": int(
            CI_RANDOM_STATE
        ),
    }

    atomic_write_json(
        audit,
        audit_path,
    )

    print(
        f"[RAW] MAE={raw_point['Raw_MAE']:.4f}; "
        f"RMSE={raw_point['Raw_RMSE']:.4f}; "
        f"R2={raw_point['Raw_R2']:.4f}; "
        f"CCC={raw_point['Raw_CCC']:.4f}"
    )

    print(
        f"[LTP tau={selected_tau:.2f}] "
        f"MAE={ltp_metrics['MAE']:.4f}; "
        f"RMSE={ltp_metrics['RMSE']:.4f}; "
        f"R2={ltp_metrics['R2']:.4f}; "
        f"CCC={ltp_metrics['CCC']:.4f}; "
        f"Exact={ltp_metrics['ExactMatchRate']:.4f}; "
        f"<=1mm={ltp_metrics['ClinicalApproxMatchRate_le_1mm']:.4f}; "
        f"QWK={ltp_metrics['QWK']:.4f}"
    )

    print(
        f"[SAVED] {labeled_path}"
    )
    print(
        f"[SAVED] {mapping_metrics_path}"
    )

    return {
        "raw_summary": raw_summary,
        "mapping_rows": mapping_rows,
        "pair_rows": pair_rows,
        "labeled_predictions": labeled_df.drop(
            columns=["_match_id"]
        ),
        "audit": audit,
    }



def main():
    run_projection_self_tests()

    print("=" * 120)
    print(
        "Locked final RBF-SVR evaluation on 8 Internal Test / External / Prospective cohorts"
    )
    print("=" * 120)

    metadata, feature_names, specs, selected_tau = (
        load_locked_metadata()
    )

    model = load_locked_model(
        metadata,
        feature_names,
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Model directory : {MODEL_DIR}"
    )
    print(
        f"Model file      : {MODEL_PATH}"
    )
    print(
        f"Metadata        : {METADATA_PATH}"
    )
    print(
        f"Output root     : {RESULT_ROOT}"
    )
    print(
        f"Model           : {metadata['model_key']} | {metadata['model']}"
    )
    print(
        f"Feature set     : {metadata['dataset']}"
    )
    print(
        f"Features        : {len(feature_names)}"
    )
    print(
        f"Train specs     : {len(specs)}"
    )
    print(
        f"Frozen LTP tau  : {selected_tau}"
    )
    print(
        f"Bootstrap       : {N_BOOTSTRAP_CI}, seed={CI_RANDOM_STATE}"
    )
    print("=" * 120)

    preflight_rows = preflight(
        metadata,
        feature_names,
        specs,
        selected_tau,
    )

    atomic_write_csv(
        pd.DataFrame(
            preflight_rows
        ),
        RESULT_ROOT
        / "00_path_check.csv",
    )

    raw_rows = []
    mapping_rows = []
    pair_rows = []
    audit_rows = []
    prediction_frames = []
    error_rows = []

    for i, cfg in enumerate(
        DATASETS,
        start=1,
    ):
        print(
            f"\n[{i:02d}/{len(DATASETS):02d}] "
            f"{cfg['name']}"
        )

        try:
            result = evaluate_one_dataset(
                cfg=cfg,
                model=model,
                metadata=metadata,
                feature_names=feature_names,
                specs=specs,
                selected_tau=selected_tau,
            )

            raw_rows.append(
                result["raw_summary"]
            )

            mapping_rows.extend(
                result["mapping_rows"]
            )

            pair_rows.extend(
                result["pair_rows"]
            )

            audit_rows.append({
                "dataset": cfg["name"],
                "cohort": cfg["cohort"],
                "variant": cfg["variant"],
                "status": "SUCCESS",
                "n_samples": result[
                    "audit"
                ]["n_samples"],
                "n_features": result[
                    "audit"
                ]["n_features"],
                "selected_LTP_tau": (
                    selected_tau
                ),
            })

            pred_global = result[
                "labeled_predictions"
            ].copy()

            pred_global.insert(
                0,
                "dataset",
                cfg["name"],
            )

            pred_global.insert(
                1,
                "cohort",
                cfg["cohort"],
            )

            pred_global.insert(
                2,
                "variant",
                cfg["variant"],
            )

            prediction_frames.append(
                pred_global
            )

        except Exception as exc:
            error_rows.append({
                "dataset": cfg["name"],
                "cohort": cfg["cohort"],
                "variant": cfg["variant"],
                "stage": (
                    "locked_model_prediction_or_evaluation"
                ),
                "error_type": type(
                    exc
                ).__name__,
                "error_message": str(
                    exc
                ),
                "traceback": traceback.format_exc(),
            })

            print(
                f"[ERROR] {cfg['name']} | "
                f"{type(exc).__name__}: {exc}"
            )

            if not CONTINUE_ON_ERROR:
                raise

    if raw_rows:
        atomic_write_csv(
            pd.DataFrame(
                raw_rows
            ),
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_raw_continuous_metrics.csv",
        )

    if mapping_rows:
        mapping_df = pd.DataFrame(
            mapping_rows
        )

        atomic_write_csv(
            mapping_df,
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_four_mapping_metrics.csv",
        )

        ltp_df = mapping_df.loc[
            mapping_df["mapping"] == "LTP"
        ].copy()

        atomic_write_csv(
            ltp_df,
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_LTP_metrics.csv",
        )

    if pair_rows:
        atomic_write_csv(
            pd.DataFrame(
                pair_rows
            ),
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_paired_mapping_difference_bootstrap95CI.csv",
        )

    if audit_rows:
        atomic_write_csv(
            pd.DataFrame(
                audit_rows
            ),
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_prediction_audit_summary.csv",
        )

    if prediction_frames:
        atomic_write_csv(
            pd.concat(
                prediction_frames,
                ignore_index=True,
            ),
            RESULT_ROOT
            / "00_R05_RBF_SVR_all_8_datasets_case_predictions_WITH_LABELS.csv",
        )

    if error_rows:
        atomic_write_csv(
            pd.DataFrame(
                error_rows
            ),
            RESULT_ROOT
            / "00_errors.csv",
        )
    else:
        atomic_write_csv(
            pd.DataFrame([
                {
                    "status": "No errors",
                    "n_errors": 0,
                }
            ]),
            RESULT_ROOT
            / "00_errors.csv",
        )

    run_metadata = {
        "status": (
            "completed"
            if not error_rows
            else "completed_with_errors"
        ),
        "n_datasets_planned": int(
            len(DATASETS)
        ),
        "n_datasets_success": int(
            len(raw_rows)
        ),
        "n_errors": int(
            len(error_rows)
        ),
        "model_directory": str(
            MODEL_DIR
        ),
        "model_file": str(
            MODEL_PATH
        ),
        "metadata_file": str(
            METADATA_PATH
        ),
        "model_key": metadata[
            "model_key"
        ],
        "model": metadata[
            "model"
        ],
        "dataset_feature_set": metadata[
            "dataset"
        ],
        "training_mode": metadata[
            "training_mode"
        ],
        "n_features": int(
            len(feature_names)
        ),
        "best_params": metadata[
            "best_params"
        ],
        "selected_LTP_tau": float(
            selected_tau
        ),
        "Train_fixed_specification_catalog_mm": (
            specs.tolist()
        ),
        "mappings": list(
            MAPPING_KEYS
        ),
        "bootstrap_n": int(
            N_BOOTSTRAP_CI
        ),
        "bootstrap_seed": int(
            CI_RANDOM_STATE
        ),
        "bootstrap_method": (
            "paired patient-level non-stratified percentile 95% CI"
        ),
        "model_refit": False,
        "hyperparameter_reselection": False,
        "LTP_tau_reselection": False,
        "feature_reselection": False,
        "Zscore_redone": False,
        "pvalue_redone": False,
        "Pearson_redone": False,
        "LASSO_redone": False,
        "labels_used_for_prediction_generation": False,
        "labels_used_only_for_final_evaluation": True,
        "output_root": str(
            RESULT_ROOT
        ),
        "python": sys.version.replace(
            "\n",
            " ",
        ),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    atomic_write_json(
        run_metadata,
        RESULT_ROOT
        / "00_run_metadata.json",
    )

    print("\n" + "=" * 120)
    print('Finished prediction and evaluation for all eight datasets.')
    print("=" * 120)
    print(
        f'Success: {len(raw_rows)}/{len(DATASETS)}'
    )
    print(
        f'Error: {len(error_rows)}'
    )
    print(
        f'Output: {RESULT_ROOT}'
    )
    print("=" * 120)

    if error_rows:
        raise RuntimeError(
            f" contains {len(error_rows)} datasets failed. See: {RESULT_ROOT / '00_errors.csv'}"
        )


if __name__ == "__main__":
    main()
