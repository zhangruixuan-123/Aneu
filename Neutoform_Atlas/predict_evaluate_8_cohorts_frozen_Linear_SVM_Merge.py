#!/usr/bin/env python3



from __future__ import annotations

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



import csv
import hashlib
import json
import math
import sys
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)



ENCODING = "utf-8-sig"
LABEL_COL = "intracranial_stent"
PREDICTION_COLUMN = "intracranial_stent_Pre"
POSITIVE_CLASS = 1

ALLOW_OVERWRITE = False

STRICT_SKLEARN_VERSION_MATCH = True

N_BOOTSTRAP_CI = 5000
CI_CONFIDENCE_LEVEL = 0.95
CI_RANDOM_STATE = 20260903

EXPECTED_DATASET = "WholeROI-Rad_MaxROI-Rad_PeriROI-Rad"
EXPECTED_LAMBDA = "Merge"
EXPECTED_MODEL_KEY = "03_Linear_SVM"
EXPECTED_MODEL_NAME = "Linear SVM"
EXPECTED_LABEL_COL = "intracranial_stent"
EXPECTED_KERNEL = "linear"
EXPECTED_PROBABILITY = False
EXPECTED_N_FEATURES = 83

BOOTSTRAP_METRICS = (
    "AUROC",
    "AUPRC",
    "Accuracy",
    "BalancedAccuracy",
    "F1",
    "Sensitivity",
    "Specificity",
    "Precision_PPV",
    "NPV",
    "MCC",
)



MODEL_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Result', 'Merge', 'Model_Merge', 'Merge', 'WholeROI-Rad_MaxROI-Rad_PeriROI-Rad', '03_Linear_SVM')
)

MODEL_PATH = MODEL_DIR / "final_model.joblib"
METADATA_PATH = MODEL_DIR / "training_metadata.json"
BEST_PARAMS_PATH = MODEL_DIR / "best_search_parameters.csv"



INPUT_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Data_Test')
)

OUTPUT_ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Neutoform_Atlas', 'Test_Result', 'Merge_Pre')
)



LABEL_EXTERNAL_SANTAI = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'WaibuTest', 'Santai', 'WaibuTest_Santai_label.csv')
)

LABEL_EXTERNAL_SIYUAN = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'WaibuTest', 'Siyuan', 'WaibuTest_Siyuan_label.csv')
)

LABEL_INTERNAL_TEST = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Interal', 'Test', 'Interal_Test_label.csv')
)

LABEL_PROSPECTIVE_INTERNAL = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Qianzhan', 'Interal_Pre', 'Qianzhan_Interal_label.csv')
)

LABEL_PROSPECTIVE_SANTAI = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', '\u6570\u636e\u6c47\u603b', 'Qianzhan', 'Santai_Pre', 'Qianzhan_Santai_Label.csv')
)



@dataclass(frozen=True)
class EvaluationTask:
    name: str
    paired_variant_group: str
    feature_variant: str
    input_csv: Path
    label_csv: Path
    output_dir: Path

    @property
    def prediction_csv(self) -> Path:
        return self.output_dir / (
            self.input_csv.stem
            + "_intracranial_stent_Pre_Linear_SVM.csv"
        )

    @property
    def metrics_csv(self) -> Path:
        return self.output_dir / (
            self.input_csv.stem
            + "_metrics_Linear_SVM.csv"
        )


TASKS: Tuple[EvaluationTask, ...] = (
    EvaluationTask(
        name="ExternalTest_Santai_Origin",
        paired_variant_group="ExternalTest_Santai",
        feature_variant="Origin",
        input_csv=(
            INPUT_ROOT
            / "ExternalTest_Santai"
            / "Origin"
            / "WaibuTest_Santai_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_EXTERNAL_SANTAI,
        output_dir=OUTPUT_ROOT / "ExternalTest_Santai" / "Origin",
    ),
    EvaluationTask(
        name="ExternalTest_Santai_Pre",
        paired_variant_group="ExternalTest_Santai",
        feature_variant="Pre",
        input_csv=(
            INPUT_ROOT
            / "ExternalTest_Santai"
            / "Pre"
            / "WaibuTest_Santai_Pre_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_EXTERNAL_SANTAI,
        output_dir=OUTPUT_ROOT / "ExternalTest_Santai" / "Pre",
    ),
    EvaluationTask(
        name="ExternalTest_Siyuan_Origin",
        paired_variant_group="ExternalTest_Siyuan",
        feature_variant="Origin",
        input_csv=(
            INPUT_ROOT
            / "ExternalTest_Siyuan"
            / "Origin"
            / "WaibuTest_Siyuan_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_EXTERNAL_SIYUAN,
        output_dir=OUTPUT_ROOT / "ExternalTest_Siyuan" / "Origin",
    ),
    EvaluationTask(
        name="ExternalTest_Siyuan_Pre",
        paired_variant_group="ExternalTest_Siyuan",
        feature_variant="Pre",
        input_csv=(
            INPUT_ROOT
            / "ExternalTest_Siyuan"
            / "Pre"
            / "WaibuTest_Siyuan_Pre_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_EXTERNAL_SIYUAN,
        output_dir=OUTPUT_ROOT / "ExternalTest_Siyuan" / "Pre",
    ),
    EvaluationTask(
        name="Interal_Test_Origin",
        paired_variant_group="Interal_Test",
        feature_variant="Origin",
        input_csv=(
            INPUT_ROOT
            / "Interal_Test"
            / "Origin"
            / "Interal_Test_Origin_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_INTERNAL_TEST,
        output_dir=OUTPUT_ROOT / "Interal_Test" / "Origin",
    ),
    EvaluationTask(
        name="Interal_Test_Pre",
        paired_variant_group="Interal_Test",
        feature_variant="Pre",
        input_csv=(
            INPUT_ROOT
            / "Interal_Test"
            / "Pre"
            / "Interal_Test_Pre_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_INTERNAL_TEST,
        output_dir=OUTPUT_ROOT / "Interal_Test" / "Pre",
    ),
    EvaluationTask(
        name="Prospective_Interal_Pre",
        paired_variant_group="Prospective_Interal",
        feature_variant="Pre",
        input_csv=(
            INPUT_ROOT
            / "Prospective"
            / "Interal_Pre"
            / "Qianzhan_Interal_Pre_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_PROSPECTIVE_INTERNAL,
        output_dir=OUTPUT_ROOT / "Prospective" / "Interal_Pre",
    ),
    EvaluationTask(
        name="Prospective_Santai_Pre",
        paired_variant_group="Prospective_Santai",
        feature_variant="Pre",
        input_csv=(
            INPUT_ROOT
            / "Prospective"
            / "Santai_Pre"
            / "Qianzhan_Santai_Pre_WholeROI-Rad_MaxROI-Rad_PeriROI-Rad.csv"
        ),
        label_csv=LABEL_PROSPECTIVE_SANTAI,
        output_dir=OUTPUT_ROOT / "Prospective" / "Santai_Pre",
    ),
)

SUMMARY_PATH = OUTPUT_ROOT / "00_all_8_cohorts_metrics_summary_Linear_SVM.csv"
PREFLIGHT_AUDIT_PATH = OUTPUT_ROOT / "00_preflight_audit_Linear_SVM.csv"
MODEL_AUDIT_PATH = OUTPUT_ROOT / "00_model_audit_Linear_SVM.csv"
RUN_INFO_PATH = OUTPUT_ROOT / "00_run_info_Linear_SVM.csv"



def fail(message: str) -> None:
    raise RuntimeError(message)


def duplicate_items(values: Sequence[str]) -> List[str]:
    counts = Counter(values)
    seen = set()
    result = []
    for value in values:
        if counts[value] > 1 and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def format_items(items: Sequence[str], limit: int = 30) -> str:
    items = list(items)
    if len(items) <= limit:
        return repr(items)
    return repr(items[:limit]) + f' ... (plus {len(items) - limit} entries)'


def json_equal(a, b) -> bool:
    return json.dumps(
        a,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    ) == json.dumps(
        b,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def numeric_equal(a, b, atol: float = 1e-12) -> bool:
    try:
        return math.isclose(
            float(a),
            float(b),
            rel_tol=1e-12,
            abs_tol=atol,
        )
    except Exception:
        return a == b


def atomic_temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")


def cleanup_paths(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            if path.exists():
                path.unlink()
        except Exception as exc:
            print(
                f'[WARNING] Could not clean up {path}: {type(exc).__name__}: {exc}'
            )


def nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def check_output_destination(path: Path, description: str) -> Dict[str, object]:
    if path.exists():
        if not path.is_dir():
            fail(f'{description}: the output path exists but is not a directory:\n{path}')
        existing_parent = path
    else:
        existing_parent = nearest_existing_parent(path)
        if not existing_parent.exists() or not existing_parent.is_dir():
            fail(
                f'{description}: no existing parent directory is available for creating the output directory:\n{path}'
            )

    if not os.access(existing_parent, os.W_OK):
        fail(
            f'{description}: existing parent directory is not writable:\n{existing_parent}'
        )

    return {
        "requested_output_dir": str(path),
        "nearest_existing_parent": str(existing_parent),
        "requested_output_dir_exists": bool(path.exists()),
        "nearest_existing_parent_writable": True,
    }



def read_raw_header(path: Path) -> List[str]:
    with path.open("r", encoding=ENCODING, newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            fail(f'CSV is empty:\n{path}')
    if header:
        header[0] = header[0].lstrip("\ufeff")
    return header


def validate_raw_csv_structure(
    path: Path,
    description: str,
    require_first_column_id: bool,
) -> Dict[str, object]:
    if not path.exists():
        fail(f'{description}: file not found:\n{path}')
    if not path.is_file():
        fail(f'{description}: path is not a file:\n{path}')

    header = read_raw_header(path)
    if len(header) < 2:
        fail(f'{description}: CSV requires at least two columns.')

    empty_headers = [
        i + 1 for i, name in enumerate(header)
        if str(name).strip() == ""
    ]
    if empty_headers:
        fail(f'{description}: empty column name at column={empty_headers}')

    duplicates = duplicate_items(header)
    if duplicates:
        fail(
            f'{description}: duplicate column name: {format_items(duplicates)}'
        )

    if require_first_column_id and header[0] != "ID":
        fail(
            f"{description}: the first column header must be exactly 'ID'; current={header[0]!r}"
        )

    if "ID" not in header:
        fail(f"{description}: the 'ID' column was not found.")

    id_index = header.index("ID")
    normalized_to_first_line: Dict[str, int] = {}
    normalized_ids: List[str] = []

    with path.open("r", encoding=ENCODING, newline="") as f:
        reader = csv.reader(f)
        next(reader)

        for physical_line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                fail(
                    f'{description}: row {physical_line} fields={len(row)}, header column count={len(header)}'
                )

            normalized_id = row[id_index].strip()
            if normalized_id == "":
                fail(f'{description}: row {physical_line} has an empty ID.')

            if normalized_id in normalized_to_first_line:
                first_line = normalized_to_first_line[normalized_id]
                fail(
                    f'{description}: duplicate ID {normalized_id!r}; first seen on row {first_line}; repeated on row {physical_line} rows.'
                )

            normalized_to_first_line[normalized_id] = physical_line
            normalized_ids.append(normalized_id)

    if not normalized_ids:
        fail(f'{description}: no case data.')

    return {
        "header": header,
        "n_rows": len(normalized_ids),
        "n_columns": len(header),
        "normalized_ids": normalized_ids,
    }


def load_checked_csv(
    path: Path,
    description: str,
    require_first_column_id: bool,
) -> pd.DataFrame:
    structure = validate_raw_csv_structure(
        path,
        description,
        require_first_column_id=require_first_column_id,
    )

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding=ENCODING,
        low_memory=False,
    )

    if df.columns.tolist() != structure["header"]:
        fail(f'{description}: pandas changed the column structure relative to the original CSV.')

    if len(df) != structure["n_rows"]:
        fail(f'{description}: pandas changed the sample count relative to the original CSV.')

    normalized_ids = df["ID"].astype(str).str.strip()
    if normalized_ids.tolist() != structure["normalized_ids"]:
        fail(f'{description}: pandas changed the ID values or order relative to the original CSV.')

    df = df.copy()
    df["ID"] = normalized_ids
    return df



def load_training_metadata() -> Dict:
    if not METADATA_PATH.exists():
        fail(f'training_metadata.json is missing:\n{METADATA_PATH}')

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    required = {
        "dataset",
        "lambda",
        "model_key",
        "model",
        "model_family",
        "feature_names",
        "label_col",
        "random_state",
        "training_mode",
        "best_search_params",
        "train_feature_file",
        "train_label_file",
        "sklearn_version",
    }
    missing = sorted(required - set(metadata))
    if missing:
        fail(f'training_metadata.json is missing a field: {missing}')

    expected_identity = {
        "dataset": EXPECTED_DATASET,
        "lambda": EXPECTED_LAMBDA,
        "model_key": EXPECTED_MODEL_KEY,
        "model": EXPECTED_MODEL_NAME,
        "label_col": EXPECTED_LABEL_COL,
    }
    for key, expected in expected_identity.items():
        actual = metadata.get(key)
        if actual != expected:
            fail(
                f'Incorrect model identity in metadata: {key} expected={expected!r}, actual={actual!r}'
            )

    feature_names = metadata["feature_names"]
    if not isinstance(feature_names, list) or not feature_names:
        fail('Metadata feature_names must be a nonempty list.')
    if len(feature_names) != len(set(feature_names)):
        fail(
            f'Metadata feature_names contains duplicates: {format_items(duplicate_items(feature_names))}'
        )
    if len(feature_names) != EXPECTED_N_FEATURES:
        fail(
            f'Incorrect metadata feature count: expected={EXPECTED_N_FEATURES}, actual={len(feature_names)}'
        )

    trained_version = str(metadata["sklearn_version"])
    current_version = str(sklearn.__version__)
    if STRICT_SKLEARN_VERSION_MATCH and current_version != trained_version:
        fail(
            f'The scikit-learn version differs from training. Processing stopped to avoid unpredictable joblib behavior across versions.\nTraining scikit-learn version={trained_version}\nCurrent scikit-learn version={current_version}'
        )

    return metadata


def load_and_validate_frozen_model(metadata: Dict):
    if not MODEL_PATH.exists():
        fail(f'final_model.joblib is missing:\n{MODEL_PATH}')

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict):
        fail('final_model.joblib must be a dictionary bundle containing estimator and feature_names.')

    required = {
        "estimator",
        "dataset",
        "lambda",
        "model_key",
        "model",
        "model_family",
        "feature_names",
        "label_col",
        "random_state",
        "training_mode",
        "best_search_params",
        "train_feature_file",
        "train_label_file",
        "sklearn_version",
    }
    missing = sorted(required - set(bundle))
    if missing:
        fail(f'The final_model.joblib bundle is missing a field: {missing}')

    compare_keys = sorted(required - {"estimator"})
    mismatches = []
    for key in compare_keys:
        if key in metadata and not json_equal(bundle[key], metadata[key]):
            mismatches.append(
                f"{key}: bundle={bundle[key]!r}, metadata={metadata[key]!r}"
            )
    if mismatches:
        fail(
            'final_model.joblib disagrees with training_metadata.json:\n- '
            + "\n- ".join(mismatches[:30])
        )

    expected_identity = {
        "dataset": EXPECTED_DATASET,
        "lambda": EXPECTED_LAMBDA,
        "model_key": EXPECTED_MODEL_KEY,
        "model": EXPECTED_MODEL_NAME,
        "label_col": EXPECTED_LABEL_COL,
    }
    for key, expected in expected_identity.items():
        actual = bundle.get(key)
        if actual != expected:
            fail(
                f'Incorrect model identity in the bundle: {key} expected={expected!r}, actual={actual!r}'
            )

    feature_names = list(bundle["feature_names"])
    if len(feature_names) != EXPECTED_N_FEATURES:
        fail(
            f'Incorrect bundle feature count: expected={EXPECTED_N_FEATURES}, actual={len(feature_names)}'
        )
    if len(feature_names) != len(set(feature_names)):
        fail('Bundle feature_names contains duplicates.')

    estimator = bundle["estimator"]
    if not hasattr(estimator, "n_features_in_"):
        fail('The estimator lacks n_features_in_ and appears to be unfitted.')
    if int(estimator.n_features_in_) != len(feature_names):
        fail(
            f'estimator.n_features_in_ differs from the bundle feature count: {estimator.n_features_in_} vs {len(feature_names)}'
        )

    if hasattr(estimator, "feature_names_in_"):
        estimator_feature_names = np.asarray(
            estimator.feature_names_in_, dtype=str
        ).tolist()
        if estimator_feature_names != feature_names:
            fail('The order of estimator.feature_names_in_ differs from bundle feature_names.')

    if not hasattr(estimator, "classes_"):
        fail('The estimator lacks classes_.')
    classes = np.asarray(estimator.classes_).tolist()
    if classes != [0, 1]:
        fail(
            f'Linear SVM classes_ must be exactly [0, 1]; current={classes}; cannot safely interpret the positive direction of decision_function.'
        )

    if not hasattr(estimator, "predict"):
        fail('The estimator lacks predict().')
    if not hasattr(estimator, "decision_function"):
        fail('The Linear SVM estimator lacks decision_function().')

    params = estimator.get_params(deep=True) if hasattr(estimator, "get_params") else {}
    if params.get("kernel") != EXPECTED_KERNEL:
        fail(
            f"The current estimator kernel is not {EXPECTED_KERNEL!r}：{params.get('kernel')!r}"
        )
    if bool(params.get("probability", False)) != EXPECTED_PROBABILITY:
        fail(
            f"The estimator probability parameter differs from the expected value: {params.get('probability')!r}"
        )

    for key, expected_value in bundle["best_search_params"].items():
        if key not in params:
            fail(f'The estimator lacks a parameter from best_search_params: {key!r}。')
        if not numeric_equal(params[key], expected_value):
            fail(
                f'Estimator parameter {key} differs from bundle best_search_params: estimator={params[key]!r}, bundle={expected_value!r}'
            )

    return bundle, estimator, feature_names


def validate_best_search_parameters(metadata: Dict, estimator) -> None:
    if not BEST_PARAMS_PATH.exists():
        fail(f'best_search_parameters.csv is missing:\n{BEST_PARAMS_PATH}')

    df = pd.read_csv(
        BEST_PARAMS_PATH,
        dtype=str,
        keep_default_na=False,
        encoding=ENCODING,
    )
    if not {"parameter", "value"}.issubset(df.columns):
        fail('best_search_parameters.csv must include parameter and value columns.')
    if df["parameter"].duplicated().any():
        fail('best_search_parameters.csv contains duplicate parameter values.')

    csv_params = {
        str(row["parameter"]).strip(): str(row["value"]).strip()
        for _, row in df.iterrows()
    }
    metadata_params = metadata["best_search_params"]
    if set(csv_params) != set(metadata_params):
        fail(
            f'The parameter set in best_search_parameters.csv differs from metadata: CSV={sorted(csv_params)}, metadata={sorted(metadata_params)}'
        )

    estimator_params = estimator.get_params(deep=True)
    for key, expected in metadata_params.items():
        raw = csv_params[key]
        try:
            csv_value = float(raw)
        except Exception:
            csv_value = raw

        if not numeric_equal(csv_value, expected):
            fail(
                f'In best_search_parameters.csv, {key} differs from metadata: CSV={raw!r}, metadata={expected!r}'
            )
        if not numeric_equal(estimator_params[key], expected):
            fail(f'In the estimator, {key} differs from metadata best_search_params.')



def load_label_table(path: Path, description: str) -> pd.DataFrame:
    df = load_checked_csv(
        path,
        description,
        require_first_column_id=False,
    )

    if LABEL_COL not in df.columns:
        fail(
            f'{description}: label column not found: {LABEL_COL!r}。'
        )

    out = df[["ID", LABEL_COL]].copy()
    try:
        y_numeric = pd.to_numeric(out[LABEL_COL], errors="raise")
    except Exception as exc:
        fail(f'{description}: label {LABEL_COL} contains nonnumeric values: {exc}')

    y_values = y_numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(y_values).all():
        fail(f'{description}: labels contain NaN or Inf.')
    if not np.allclose(y_values, np.round(y_values)):
        fail(f'{description}: labels must be the integers 0 or 1.')

    y_int = np.round(y_values).astype(int)
    unique = sorted(np.unique(y_int).tolist())
    if set(unique) - {0, 1}:
        fail(
            f'{description}: labels must be 0 or 1; unique values={unique}'
        )

    out[LABEL_COL] = y_int
    return out.reset_index(drop=True)



def prepare_task(
    task: EvaluationTask,
    feature_names: Sequence[str],
    label_cache: Dict[Path, pd.DataFrame],
) -> Dict[str, object]:
    feature_df = load_checked_csv(
        task.input_csv,
        f"Feature [{task.name}]",
        require_first_column_id=True,
    )

    input_features = [c for c in feature_df.columns if c != "ID"]
    missing_features = [
        feature for feature in feature_names
        if feature not in input_features
    ]
    if missing_features:
        fail(
            f'[{task.name}] Missing required model feature {len(missing_features)} entries:\n{format_items(missing_features, limit=100)}'
        )

    extra_features = [
        feature for feature in input_features
        if feature not in set(feature_names)
    ]

    numeric_columns = []
    for feature in feature_names:
        raw = feature_df[feature]
        blank = raw.astype(str).str.strip().eq("")
        if blank.any():
            examples = (
                np.flatnonzero(blank.to_numpy())[:10] + 2
            ).tolist()
            fail(
                f'[{task.name}] Feature {feature!r} contains missing values; example physical CSV rows={examples}'
            )

        try:
            numeric = pd.to_numeric(raw, errors="raise")
        except Exception as exc:
            fail(
                f'[{task.name}] Feature {feature!r} contains nonnumeric content: {exc}'
            )

        values = numeric.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            bad = np.flatnonzero(~np.isfinite(values))[:10]
            examples = [
                {
                    "csv_line": int(i + 2),
                    "ID": feature_df["ID"].iloc[i],
                    "value": raw.iloc[i],
                }
                for i in bad
            ]
            fail(
                f'[{task.name}] Feature {feature!r} contains NaN or Inf. Examples={examples}'
            )

        numeric_columns.append(values)

    X_feature_order = np.column_stack(numeric_columns).astype(
        np.float64, copy=False
    )

    if task.label_csv not in label_cache:
        label_cache[task.label_csv] = load_label_table(
            task.label_csv,
            f"Label [{task.label_csv.name}]",
        )
    label_df = label_cache[task.label_csv]

    feature_ids = set(feature_df["ID"])
    label_ids = set(label_df["ID"])
    missing_from_features = sorted(label_ids - feature_ids)
    extra_in_features = sorted(feature_ids - label_ids)
    if missing_from_features or extra_in_features:
        fail(
            f'[{task.name}] The feature and label ID sets differ.\nIDs in labels but missing from features={len(missing_from_features)}，examples={missing_from_features[:10]}\nExtra feature IDs={len(extra_in_features)}，examples={extra_in_features[:10]}'
        )

    aligned = feature_df[["ID"]].merge(
        label_df,
        on="ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if aligned[LABEL_COL].isna().any():
        fail(f'[{task.name}] Labels are missing after the ID merge.')

    if aligned["ID"].tolist() != feature_df["ID"].tolist():
        fail(f'[{task.name}] The ID merge changed the original case order.')

    y_true = aligned[LABEL_COL].to_numpy(dtype=int)
    ids = aligned["ID"].to_numpy(dtype=str)

    if X_feature_order.shape != (len(ids), len(feature_names)):
        fail(
            f'[{task.name}] Unexpected model input matrix shape: {X_feature_order.shape}'
        )

    return {
        "task": task,
        "ids": ids,
        "X": X_feature_order,
        "y_true": y_true,
        "n_rows": len(ids),
        "n_input_features": len(input_features),
        "n_model_features": len(feature_names),
        "n_extra_features_ignored": len(extra_features),
        "extra_features_ignored": extra_features,
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
    }



def frozen_predict(estimator, prepared: Dict[str, object]) -> Dict[str, object]:
    task: EvaluationTask = prepared["task"]
    X = prepared["X"]

    y_pred_raw = np.asarray(estimator.predict(X)).reshape(-1)
    y_score_raw = np.asarray(
        estimator.decision_function(X),
        dtype=float,
    ).reshape(-1)

    if len(y_pred_raw) != prepared["n_rows"]:
        fail(f'[{task.name}] estimator.predict() returned an incorrect number of values.')
    if len(y_score_raw) != prepared["n_rows"]:
        fail(f'[{task.name}] decision_function() returned an incorrect number of values.')

    try:
        y_pred_float = y_pred_raw.astype(np.float64)
    except Exception as exc:
        fail(f'[{task.name}] Predicted classes cannot be converted to numbers: {exc}')

    if not np.isfinite(y_pred_float).all():
        fail(f'[{task.name}] y_pred contains NaN or Inf.')
    if not np.all(np.isin(y_pred_float, [0.0, 1.0])):
        fail(
            f'[{task.name}] y_pred is not strictly binary: {np.unique(y_pred_float).tolist()}'
        )
    if not np.isfinite(y_score_raw).all():
        fail(f'[{task.name}] decision_function y_score contains NaN or Inf.')

    y_pred = y_pred_float.astype(int)

    return {
        **prepared,
        "y_pred": y_pred,
        "y_score": y_score_raw,
        "score_type": "decision_function",
    }



def calculate_metrics(
    y_true,
    y_pred,
    y_score,
) -> Tuple[Dict[str, object], str]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if not (len(y_true) == len(y_pred) == len(y_score)):
        fail('y_true, y_pred, and y_score lengths differ.')
    if set(np.unique(y_pred).tolist()) - {0, 1}:
        fail('y_pred must be strictly binary.')
    if not np.isfinite(y_score).all():
        fail('y_score contains NaN or Inf.')

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    unique_true = sorted(np.unique(y_true).tolist())
    both_classes = set(unique_true) == {0, 1}
    reasons = []

    accuracy = float(accuracy_score(y_true, y_pred))

    if both_classes:
        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        sensitivity = float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
        specificity = float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        )
        ppv = float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        )
        npv = (
            float(tn / (tn + fn))
            if (tn + fn) > 0
            else np.nan
        )
        if not np.isfinite(npv):
            reasons.append("NPV undefined because TN+FN=0 (no predicted negatives).")
        mcc = float(matthews_corrcoef(y_true, y_pred))
    else:
        auroc = np.nan
        auprc = np.nan
        balanced_accuracy = np.nan

        sensitivity = (
            float(tp / (tp + fn))
            if (tp + fn) > 0
            else np.nan
        )
        specificity = (
            float(tn / (tn + fp))
            if (tn + fp) > 0
            else np.nan
        )
        ppv = (
            float(tp / (tp + fp))
            if (tp + fp) > 0
            else np.nan
        )
        npv = (
            float(tn / (tn + fn))
            if (tn + fn) > 0
            else np.nan
        )
        f1_denom = 2 * tp + fp + fn
        f1 = float((2 * tp) / f1_denom) if f1_denom > 0 else np.nan

        mcc_denom = math.sqrt(
            (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        )
        mcc = (
            float((tp * tn - fp * fn) / mcc_denom)
            if mcc_denom > 0
            else np.nan
        )

        reasons.append(
            "True labels contain only one class; AUROC, AUPRC and BalancedAccuracy "
            "are not reported because two-class discrimination cannot be assessed."
        )
        if not np.isfinite(sensitivity):
            reasons.append("Sensitivity undefined because there are no true positives in the cohort.")
        if not np.isfinite(specificity):
            reasons.append("Specificity undefined because there are no true negatives in the cohort.")
        if not np.isfinite(ppv):
            reasons.append("PPV undefined because there are no predicted positives.")
        if not np.isfinite(npv):
            reasons.append("NPV undefined because there are no predicted negatives.")
        if not np.isfinite(f1):
            reasons.append("F1 undefined because 2TP+FP+FN=0.")
        if not np.isfinite(mcc):
            reasons.append("MCC undefined because its denominator is zero.")

    metrics = {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Accuracy": accuracy,
        "BalancedAccuracy": balanced_accuracy,
        "F1": f1,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision_PPV": ppv,
        "NPV": npv,
        "MCC": mcc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "n_samples": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "positive_rate": float((y_true == 1).mean()),
        "predicted_positive": int((y_pred == 1).sum()),
        "predicted_negative": int((y_pred == 0).sum()),
        "predicted_positive_rate": float((y_pred == 1).mean()),
    }

    reason_text = " | ".join(reasons) if reasons else ""
    return metrics, reason_text


def percentile_ci(values, confidence_level=CI_CONFIDENCE_LEVEL):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, 0

    alpha = 1.0 - confidence_level
    lower, upper = np.percentile(
        values,
        [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)],
    )
    return float(lower), float(upper), int(len(values))


def stable_bootstrap_seed(seed_path: Path) -> int:
    text = str(seed_path.resolve()) + f"|{CI_RANDOM_STATE}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed_offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int((CI_RANDOM_STATE + seed_offset) % (2**32 - 1))


def stratified_bootstrap_metrics(
    y_true,
    y_pred,
    y_score,
    random_state: int,
) -> Tuple[Dict[str, object], str]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    unique_true = set(np.unique(y_true).tolist())
    if unique_true != {0, 1}:
        out: Dict[str, object] = {}
        for metric in BOOTSTRAP_METRICS:
            out[f"{metric}_95CI_Lower"] = np.nan
            out[f"{metric}_95CI_Upper"] = np.nan
            out[f"{metric}_95CI"] = "NA"
            out[f"{metric}_BootstrapValidN"] = 0
        return (
            out,
            "NA: true labels contain only one class, so the required stratified "
            "positive/negative patient-level bootstrap cannot be performed.",
        )

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        fail('Internal error: stratified bootstrap indices are missing a positive or negative class.')

    rng = np.random.default_rng(random_state)
    boot = {
        metric: np.full(N_BOOTSTRAP_CI, np.nan, dtype=float)
        for metric in BOOTSTRAP_METRICS
    }

    for b in range(N_BOOTSTRAP_CI):
        sampled_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sampled_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([sampled_pos, sampled_neg])

        mb, _ = calculate_metrics(
            y_true=y_true[idx],
            y_pred=y_pred[idx],
            y_score=y_score[idx],
        )
        for metric in BOOTSTRAP_METRICS:
            value = mb.get(metric, np.nan)
            boot[metric][b] = float(value) if value is not None else np.nan

    out: Dict[str, object] = {}
    for metric in BOOTSTRAP_METRICS:
        lower, upper, valid_n = percentile_ci(
            boot[metric],
            confidence_level=CI_CONFIDENCE_LEVEL,
        )
        out[f"{metric}_95CI_Lower"] = lower
        out[f"{metric}_95CI_Upper"] = upper
        out[f"{metric}_95CI"] = (
            f"{lower:.4f}-{upper:.4f}"
            if np.isfinite(lower) and np.isfinite(upper)
            else "NA"
        )
        out[f"{metric}_BootstrapValidN"] = valid_n

    return out, "OK"



def evaluate_one_task(
    result: Dict[str, object],
    model_path: Path,
) -> Dict[str, object]:
    task: EvaluationTask = result["task"]
    y_true = result["y_true"]
    y_pred = result["y_pred"]
    y_score = result["y_score"]

    metrics, metric_na_reason = calculate_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
    )

    ci_metrics, bootstrap_status = stratified_bootstrap_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        random_state=stable_bootstrap_seed(task.metrics_csv),
    )

    prediction_df = pd.DataFrame(
        {
            "ID": result["ids"],
            LABEL_COL: y_true,
            PREDICTION_COLUMN: y_pred,
            "y_score": y_score,
            "score_type": "decision_function",
        }
    )

    metrics_row = {
        "task": task.name,
        "paired_variant_group": task.paired_variant_group,
        "feature_variant": task.feature_variant,
        "dataset": EXPECTED_DATASET,
        "lambda": EXPECTED_LAMBDA,
        "model_key": EXPECTED_MODEL_KEY,
        "model": EXPECTED_MODEL_NAME,
        "score_type": "decision_function",
        "n_model_features": result["n_model_features"],
        "n_input_features": result["n_input_features"],
        "n_extra_features_ignored": result["n_extra_features_ignored"],
        "feature_file": str(task.input_csv),
        "label_file": str(task.label_csv),
        "model_file": str(model_path),
        "prediction_file": str(task.prediction_csv),
        "Metric_NA_Reason": metric_na_reason,
        "Bootstrap_Resamples": N_BOOTSTRAP_CI,
        "Bootstrap_Confidence_Level": CI_CONFIDENCE_LEVEL,
        "Bootstrap_Status": bootstrap_status,
        **metrics,
        **ci_metrics,
    }

    return {
        **result,
        "prediction_df": prediction_df,
        "metrics_row": metrics_row,
        "metrics_df": pd.DataFrame([metrics_row]),
    }



def preflight_all() -> Tuple[Dict, object, List[str], List[Dict[str, object]], pd.DataFrame, pd.DataFrame]:
    if len(TASKS) != 8:
        fail(f'TASKS must contain exactly eight tasks; current={len(TASKS)}')

    task_names = [task.name for task in TASKS]
    if len(task_names) != len(set(task_names)):
        fail('TASKS contains duplicate task names.')

    prediction_paths = [str(task.prediction_csv) for task in TASKS]
    metrics_paths = [str(task.metrics_csv) for task in TASKS]
    all_final_paths = prediction_paths + metrics_paths + [
        str(SUMMARY_PATH),
        str(PREFLIGHT_AUDIT_PATH),
        str(MODEL_AUDIT_PATH),
        str(RUN_INFO_PATH),
    ]
    if len(all_final_paths) != len(set(all_final_paths)):
        fail('The configuration contains duplicate final output paths.')

    if not ALLOW_OVERWRITE:
        conflicts = [Path(p) for p in all_final_paths if Path(p).exists()]
        if conflicts:
            fail(
                'These final outputs already exist. Processing stopped because ALLOW_OVERWRITE=False:\n'
                + "\n".join(str(p) for p in conflicts)
            )

    metadata = load_training_metadata()
    bundle, estimator, feature_names = load_and_validate_frozen_model(metadata)
    validate_best_search_parameters(metadata, estimator)

    output_checks = []
    for task in TASKS:
        check = check_output_destination(
            task.output_dir,
            f"Output [{task.name}]",
        )
        output_checks.append({"task": task.name, **check})
    output_checks.append({
        "task": "ROOT",
        **check_output_destination(OUTPUT_ROOT, "Output root"),
    })

    label_cache: Dict[Path, pd.DataFrame] = {}
    prepared = []
    audit_rows = []

    for task in TASKS:
        item = prepare_task(
            task=task,
            feature_names=feature_names,
            label_cache=label_cache,
        )
        prepared.append(item)

        audit_rows.append(
            {
                "task": task.name,
                "paired_variant_group": task.paired_variant_group,
                "feature_variant": task.feature_variant,
                "feature_file": str(task.input_csv),
                "label_file": str(task.label_csv),
                "output_dir": str(task.output_dir),
                "prediction_output": str(task.prediction_csv),
                "metrics_output": str(task.metrics_csv),
                "n_samples": item["n_rows"],
                "n_positive": item["n_positive"],
                "n_negative": item["n_negative"],
                "n_input_features": item["n_input_features"],
                "n_model_features": item["n_model_features"],
                "n_extra_features_ignored": item["n_extra_features_ignored"],
                "ID_match": "PASS",
                "feature_match": "PASS",
                "numeric_finite_check": "PASS",
                "status": "PASS",
            }
        )

    for group in ("ExternalTest_Santai", "ExternalTest_Siyuan", "Interal_Test"):
        group_items = [x for x in prepared if x["task"].paired_variant_group == group]
        if len(group_items) != 2:
            fail(f'{group}: expected two Origin/Pre tasks; actual={len(group_items)}')
        id_sets = [set(x["ids"].tolist()) for x in group_items]
        if id_sets[0] != id_sets[1]:
            fail(f'{group}: patient ID sets differ between Origin and Pre.')

    model_audit_df = pd.DataFrame(
        [
            {
                "model_file": str(MODEL_PATH),
                "metadata_file": str(METADATA_PATH),
                "best_params_file": str(BEST_PARAMS_PATH),
                "dataset": bundle["dataset"],
                "lambda": bundle["lambda"],
                "model_key": bundle["model_key"],
                "model": bundle["model"],
                "model_family": bundle["model_family"],
                "label_col": bundle["label_col"],
                "n_features": len(feature_names),
                "kernel": estimator.get_params(deep=True).get("kernel"),
                "probability": estimator.get_params(deep=True).get("probability"),
                "best_search_params_json": json.dumps(
                    bundle["best_search_params"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "random_state": bundle["random_state"],
                "training_mode": bundle["training_mode"],
                "trained_sklearn_version": bundle["sklearn_version"],
                "current_sklearn_version": sklearn.__version__,
                "model_check": "PASS",
            }
        ]
    )

    preflight_df = pd.DataFrame(audit_rows)
    output_check_df = pd.DataFrame(output_checks)
    preflight_df = preflight_df.merge(
        output_check_df[[
            "task",
            "requested_output_dir_exists",
            "nearest_existing_parent",
            "nearest_existing_parent_writable",
        ]],
        on="task",
        how="left",
        validate="one_to_one",
    )

    return metadata, estimator, feature_names, prepared, preflight_df, model_audit_df



def write_temp_csv(df: pd.DataFrame, final_path: Path) -> Path:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = atomic_temp_path(final_path)
    df.to_csv(
        temp_path,
        index=False,
        encoding=ENCODING,
        lineterminator="\n",
    )
    return temp_path


def verify_prediction_temp(
    temp_path: Path,
    expected_df: pd.DataFrame,
) -> None:
    check = pd.read_csv(
        temp_path,
        dtype={"ID": str},
        encoding=ENCODING,
    )
    if check.columns.tolist() != expected_df.columns.tolist():
        fail(f'Temporary prediction file has incorrect columns: {temp_path}')
    if len(check) != len(expected_df):
        fail(f'Temporary prediction file has an incorrect sample count: {temp_path}')
    if check["ID"].astype(str).tolist() != expected_df["ID"].astype(str).tolist():
        fail(f'Temporary prediction file has incorrect ID order: {temp_path}')

    pred_check = pd.to_numeric(
        check[PREDICTION_COLUMN], errors="raise"
    ).to_numpy(dtype=int)
    pred_expected = expected_df[PREDICTION_COLUMN].to_numpy(dtype=int)
    if not np.array_equal(pred_check, pred_expected):
        fail(f'Temporary predicted classes differ from the in-memory classes: {temp_path}')

    score_check = pd.to_numeric(check["y_score"], errors="raise").to_numpy(dtype=float)
    score_expected = expected_df["y_score"].to_numpy(dtype=float)
    if not np.allclose(score_check, score_expected, rtol=0.0, atol=1e-12):
        fail(f'Temporary prediction file y_score differs from the in-memory scores: {temp_path}')


def verify_metrics_temp(
    temp_path: Path,
    expected_df: pd.DataFrame,
) -> None:
    check = pd.read_csv(temp_path, encoding=ENCODING)
    if check.columns.tolist() != expected_df.columns.tolist():
        fail(f'Temporary metrics file has incorrect columns: {temp_path}')
    if len(check) != len(expected_df):
        fail(f'Temporary metrics file has an incorrect row count: {temp_path}')


def commit_all(temp_pairs: Sequence[Tuple[Path, Path]]) -> List[Path]:
    if not ALLOW_OVERWRITE:
        conflicts = [
            final_path
            for _, final_path in temp_pairs
            if final_path.exists()
        ]
        if conflicts:
            fail(
                'Final outputs already exist before commit:\n'
                + "\n".join(str(p) for p in conflicts)
            )

    committed: List[Path] = []
    try:
        for temp_path, final_path in temp_pairs:
            if ALLOW_OVERWRITE:
                os.replace(temp_path, final_path)
            else:
                os.rename(temp_path, final_path)
            committed.append(final_path)
    except Exception:
        cleanup_paths(committed)
        cleanup_paths([temp for temp, _ in temp_pairs])
        raise

    return committed



def main() -> int:
    print("=" * 120)
    print("Frozen Linear SVM final_model.joblib -> 8 cohorts prediction + evaluation")
    print("=" * 120)
    print("NO fit | NO tuning | NO feature selection | NO Z-score | NO threshold optimization")
    print("Class prediction : estimator.predict()")
    print("AUROC/AUPRC score: estimator.decision_function() [NOT probability]")
    print(f"Expected dataset   : {EXPECTED_DATASET}")
    print(f"Expected lambda    : {EXPECTED_LAMBDA}")
    print(f"Expected model_key : {EXPECTED_MODEL_KEY}")
    print(f"Expected model     : {EXPECTED_MODEL_NAME}")
    print(f"Expected label_col : {EXPECTED_LABEL_COL}")
    print(f"Expected features  : {EXPECTED_N_FEATURES}")
    print(f"Bootstrap          : {N_BOOTSTRAP_CI} stratified patient-level percentile resamples")
    print(f"Output root        : {OUTPUT_ROOT}")
    print("=" * 120)

    print("\n[PHASE 1] Complete preflight: model + 8 inputs + 5 labels + features + outputs")
    try:
        (
            metadata,
            estimator,
            feature_names,
            prepared,
            preflight_df,
            model_audit_df,
        ) = preflight_all()
    except Exception as exc:
        print("\n" + "!" * 120)
        print("PREFLIGHT FAILED — no official result was written.")
        print(f"{type(exc).__name__}: {exc}")
        print("!" * 120)
        return 1

    print(
        "[MODEL PASS] "
        f"{metadata['model']} | p={len(feature_names)} | "
        f"kernel={estimator.get_params(deep=True).get('kernel')} | "
        f"C={estimator.get_params(deep=True).get('C')} | "
        f"sklearn={sklearn.__version__}"
    )

    for i, item in enumerate(prepared, start=1):
        print(
            f"  [{i}/8] PASS | {item['task'].name} | "
            f"n={item['n_rows']} | +={item['n_positive']} | -={item['n_negative']} | "
            f"model_features={item['n_model_features']} | "
            f"extra_ignored={item['n_extra_features_ignored']}"
        )

    print("\n[PHASE 2] Frozen estimator.predict() + decision_function() for all 8 tasks")
    try:
        predicted = []
        for i, item in enumerate(prepared, start=1):
            result = frozen_predict(estimator, item)
            predicted.append(result)
            print(
                f"  [{i}/8] PREDICTED | {item['task'].name} | "
                f"pred_1={(result['y_pred'] == 1).sum()} | "
                f"pred_0={(result['y_pred'] == 0).sum()}"
            )
    except Exception as exc:
        print("\n[PREDICTION ERROR] no official result was written.")
        print(f"{type(exc).__name__}: {exc}")
        return 2

    print("\n[PHASE 3] Metrics + 5000 stratified patient-level percentile bootstrap 95% CI")
    try:
        evaluated = []
        summary_rows = []
        for i, result in enumerate(predicted, start=1):
            evaluated_result = evaluate_one_task(
                result=result,
                model_path=MODEL_PATH,
            )
            evaluated.append(evaluated_result)
            summary_rows.append(evaluated_result["metrics_row"])

            m = evaluated_result["metrics_row"]
            auc_text = f"{m['AUROC']:.4f}" if np.isfinite(m['AUROC']) else "NA"
            ap_text = f"{m['AUPRC']:.4f}" if np.isfinite(m['AUPRC']) else "NA"
            print(
                f"  [{i}/8] EVALUATED | {result['task'].name} | "
                f"AUROC={auc_text} | AUPRC={ap_text} | "
                f"Acc={m['Accuracy']:.4f} | Bootstrap={m['Bootstrap_Status']}"
            )

        summary_df = pd.DataFrame(summary_rows)
    except Exception as exc:
        print("\n[METRICS/BOOTSTRAP ERROR] no official result was written.")
        print(f"{type(exc).__name__}: {exc}")
        return 3

    print("\n[PHASE 4] Write all temporary outputs + verify + transactional commit")

    temp_pairs: List[Tuple[Path, Path]] = []
    try:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            task.output_dir.mkdir(parents=True, exist_ok=True)

        for evaluated_result in evaluated:
            task: EvaluationTask = evaluated_result["task"]

            pred_temp = write_temp_csv(
                evaluated_result["prediction_df"],
                task.prediction_csv,
            )
            verify_prediction_temp(
                pred_temp,
                evaluated_result["prediction_df"],
            )
            temp_pairs.append((pred_temp, task.prediction_csv))

            metrics_temp = write_temp_csv(
                evaluated_result["metrics_df"],
                task.metrics_csv,
            )
            verify_metrics_temp(
                metrics_temp,
                evaluated_result["metrics_df"],
            )
            temp_pairs.append((metrics_temp, task.metrics_csv))

        summary_temp = write_temp_csv(summary_df, SUMMARY_PATH)
        verify_metrics_temp(summary_temp, summary_df)
        temp_pairs.append((summary_temp, SUMMARY_PATH))

        preflight_temp = write_temp_csv(preflight_df, PREFLIGHT_AUDIT_PATH)
        verify_metrics_temp(preflight_temp, preflight_df)
        temp_pairs.append((preflight_temp, PREFLIGHT_AUDIT_PATH))

        model_audit_temp = write_temp_csv(model_audit_df, MODEL_AUDIT_PATH)
        verify_metrics_temp(model_audit_temp, model_audit_df)
        temp_pairs.append((model_audit_temp, MODEL_AUDIT_PATH))

        run_info_df = pd.DataFrame(
            [
                {
                    "status": "completed",
                    "n_tasks": len(TASKS),
                    "model": EXPECTED_MODEL_NAME,
                    "model_key": EXPECTED_MODEL_KEY,
                    "dataset": EXPECTED_DATASET,
                    "lambda": EXPECTED_LAMBDA,
                    "label_col": LABEL_COL,
                    "n_model_features": len(feature_names),
                    "score_type": "decision_function",
                    "score_is_probability": False,
                    "bootstrap_resamples": N_BOOTSTRAP_CI,
                    "bootstrap_confidence_level": CI_CONFIDENCE_LEVEL,
                    "bootstrap_method": "stratified patient-level percentile bootstrap; frozen predictions only; no refit",
                    "origin_pre_pooled_statistics": False,
                    "model_file": str(MODEL_PATH),
                    "output_root": str(OUTPUT_ROOT),
                }
            ]
        )
        run_info_temp = write_temp_csv(run_info_df, RUN_INFO_PATH)
        verify_metrics_temp(run_info_temp, run_info_df)
        temp_pairs.append((run_info_temp, RUN_INFO_PATH))

        committed = commit_all(temp_pairs)

    except Exception as exc:
        cleanup_paths([temp for temp, _ in temp_pairs])
        print("\n[OUTPUT ERROR] official outputs were not fully committed; rollback attempted.")
        print(f"{type(exc).__name__}: {exc}")
        return 4

    print("\n[PHASE 5] Final read-back verification")
    try:
        for evaluated_result in evaluated:
            task: EvaluationTask = evaluated_result["task"]
            verify_prediction_temp(
                task.prediction_csv,
                evaluated_result["prediction_df"],
            )
            verify_metrics_temp(
                task.metrics_csv,
                evaluated_result["metrics_df"],
            )

        verify_metrics_temp(SUMMARY_PATH, summary_df)
        verify_metrics_temp(PREFLIGHT_AUDIT_PATH, preflight_df)
        verify_metrics_temp(MODEL_AUDIT_PATH, model_audit_df)

    except Exception as exc:
        cleanup_paths(committed)
        print("\n[FINAL VERIFY ERROR] final verification failed; committed files were removed where possible.")
        print(f"{type(exc).__name__}: {exc}")
        return 5

    print("\n" + "=" * 120)
    print("SUCCESS — 8/8 frozen Linear SVM prediction/evaluation tasks completed")
    print("=" * 120)
    print(f"Model     : {MODEL_PATH}")
    print(f"Summary   : {SUMMARY_PATH}")
    print(f"Preflight : {PREFLIGHT_AUDIT_PATH}")
    print(f"Model audit: {MODEL_AUDIT_PATH}")
    print("Origin and Pre were evaluated separately; no pooled patient statistics were created.")
    print("decision_function values were stored as y_score and were NOT called probabilities.")
    print("estimator.fit() was NOT executed.")
    print("Hyperparameter tuning was NOT executed.")
    print("Feature selection was NOT executed.")
    print("Z-score parameters were NOT recomputed.")
    print("Threshold optimization was NOT executed.")
    print("=" * 120)

    return 0


if __name__ == "__main__":
    sys.exit(main())
