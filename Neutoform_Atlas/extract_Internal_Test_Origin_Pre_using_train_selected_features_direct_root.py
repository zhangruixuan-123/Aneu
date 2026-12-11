

from __future__ import annotations

import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)


from pathlib import Path
from typing import Dict, List, Tuple
import csv
import hashlib
import re
import sys
import traceback

import numpy as np
import pandas as pd



ID_COLUMN = "ID"

STRICT_NUMERIC_AND_FINITE_CHECK = True

OVERWRITE_OUTPUTS = True

CSV_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")

LAMBDA_KEYS = ("lambda_min", "lambda_1se")
LAMBDA_FOLDER = {
    "lambda_min": "λmin",
    "lambda_1se": "λ1se",
}
LAMBDA_SUFFIX = {
    "lambda_min": "lambda_min",
    "lambda_1se": "lambda_1se",
}



PROJECT_ROOT = Path(
    _RESEARCH_ROOT
)

TRAIN_REFERENCE_ROOT = (
    PROJECT_ROOT
    / "Neutoform_Atlas"
    / "Data"
    / "Z-score_p-value_Pearson_LASSO_Data"
    / "Interal"
    / "Origin"
    / "train"
    / "Singal"
)

TRAIN_DIR = {
    "lambda_min": TRAIN_REFERENCE_ROOT,
    "lambda_1se": TRAIN_REFERENCE_ROOT,
}

TARGET_INPUT_ROOT = (
    PROJECT_ROOT
    / "Data"
    / '\u6570\u636e\u6c47\u603b'
    / "Interal"
    / "Test"
)

TARGET_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "Neutoform_Atlas"
    / "Data_Test"
    / "Interal_Test"
)

GLOBAL_AUDIT_ROOT = TARGET_OUTPUT_ROOT



FEATURE_LAMBDA = {
    "clinic": "lambda_1se",
    "2D_radiomics": "lambda_1se",
    "3D_radiomics": "lambda_min",
    "padding_3": "lambda_min",
}

TRAIN_FILES: Dict[str, Dict[str, str]] = {
    "clinic": {
        "lambda_1se": "Interal_Train_Origin_clinic_Zscore_p_value_Pearson_LASSO_lambda_1se.csv",
    },
    "2D_radiomics": {
        "lambda_1se": "Interal_Train_Origin_2D_radiomics_Zscore_p_value_Pearson_LASSO_lambda_1se.csv",
    },
    "3D_radiomics": {
        "lambda_min": "Interal_Train_Origin_3D_rad_features_Z-score_p_value_Pearson_LASSO_lambda_min.csv",
    },
    "padding_3": {
        "lambda_min": "Interal_Train_labels_padding_3_2D_radiomics&3D_radiomics_Zscore_p_value_Pearson_LASSO_lambda_min.csv",
    },
}

FEATURE_BLOCK_ORDER = (
    "clinic",
    "2D_radiomics",
    "3D_radiomics",
    "padding_3",
)



COHORTS = [
    {
        "name": "Interal_Test_Origin",
        "source_dir": TARGET_INPUT_ROOT / "Origin" / "Z-score",
        "output_root": TARGET_OUTPUT_ROOT / "Origin",
        "files": {
            "clinic": "Interal_Test_Origin_clinic_Z-score.csv",
            "2D_radiomics": "Interal_Test_Origin_2D_radiomics_Z-score.csv",
            "3D_radiomics": "Interal_Test_Origin_3D_rad_features_Z-score.csv",
            "padding_3": "Interal_Test_labels_padding_3_2D_radiomics&3D_radiomics_Z-score.csv",
        },
    },
    {
        "name": "Interal_Test_Pre",
        "source_dir": TARGET_INPUT_ROOT / "Pre" / "Z-score",
        "output_root": TARGET_OUTPUT_ROOT / "Pre",
        "files": {
            "clinic": "Interal_Test_clinic_Z-score.csv",
            "2D_radiomics": "Interal_Test_Pre_2D_radiomics_Final_zscore.csv",
            "3D_radiomics": "Interal_Test_Pre_3D_radiomics_Final_zscore.csv",
            "padding_3": "Interal_Test_Pre_padding_3_2D_radiomics&3D_radiomics_Z-score.csv",
        },
    },
]



def find_working_encoding(path: Path) -> str:
    
    last_error = None
    for encoding in CSV_ENCODINGS:
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                f.readline()
            return encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeError(
        f"Cannot decode CSV with supported encodings: {path}\n"
        f"Tried: {CSV_ENCODINGS}\nLast error: {last_error}"
    )


def read_raw_header(path: Path, description: str) -> Tuple[List[str], str]:
    
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist:\n{path}")

    if not path.is_file():
        raise FileNotFoundError(f"{description} is not a file:\n{path}")

    encoding = find_working_encoding(path)

    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"{description} is empty:\n{path}")

    if not header:
        raise ValueError(f"{description} has no columns:\n{path}")

    header[0] = header[0].lstrip("\ufeff")

    if header[0] != ID_COLUMN:
        raise ValueError(
            f"{description}: first column must be '{ID_COLUMN}', got '{header[0]}'.\n"
            f"File: {path}"
        )

    empty_cols = [i + 1 for i, c in enumerate(header) if c == ""]
    if empty_cols:
        raise ValueError(
            f"{description} contains empty column names at positions: {empty_cols[:30]}\n"
            f"File: {path}"
        )

    seen = set()
    duplicates = []
    for c in header:
        if c in seen and c not in duplicates:
            duplicates.append(c)
        seen.add(c)

    if duplicates:
        raise ValueError(
            f"{description} contains duplicate raw column names ({len(duplicates)}):\n"
            + "\n".join(f"  - {x}" for x in duplicates[:30])
            + f"\nFile: {path}"
        )

    return header, encoding


def load_csv_strict(path: Path, description: str) -> pd.DataFrame:
    
    raw_header, encoding = read_raw_header(path, description)

    df = pd.read_csv(
        path,
        encoding=encoding,
        dtype={ID_COLUMN: "string"},
        low_memory=False,
    )

    if list(df.columns) != raw_header:
        raise RuntimeError(
            f"{description}: pandas column names differ from raw CSV header.\n"
            f"File: {path}"
        )

    if df.empty:
        print(f"[WARNING] {description} has 0 data rows: {path}")

    if df[ID_COLUMN].isna().any():
        bad_rows = (df.index[df[ID_COLUMN].isna()] + 2).tolist()
        raise ValueError(
            f"{description} contains missing IDs at CSV rows: {bad_rows[:30]}\n"
            f"File: {path}"
        )

    df[ID_COLUMN] = df[ID_COLUMN].str.strip()

    if (df[ID_COLUMN] == "").any():
        bad_rows = (df.index[df[ID_COLUMN] == ""] + 2).tolist()
        raise ValueError(
            f"{description} contains empty IDs at CSV rows: {bad_rows[:30]}\n"
            f"File: {path}"
        )

    if df[ID_COLUMN].duplicated().any():
        dup_ids = (
            df.loc[df[ID_COLUMN].duplicated(keep=False), ID_COLUMN]
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            f"{description} contains duplicate IDs ({len(dup_ids)}).\n"
            f"Examples: {dup_ids[:30]}\nFile: {path}"
        )

    return df


def get_train_selected_features(
    feature_block: str,
    lambda_key: str,
) -> Tuple[Path, List[str]]:
    
    expected_lambda = FEATURE_LAMBDA[feature_block]
    if lambda_key != expected_lambda:
        raise ValueError(
            f"Feature block {feature_block!r} is configured for {expected_lambda!r}, "
            f"not {lambda_key!r}."
        )

    train_path = TRAIN_DIR[lambda_key] / TRAIN_FILES[feature_block][lambda_key]
    header, _ = read_raw_header(
        train_path,
        description=f"TRAIN selected-feature file [{feature_block} | {lambda_key}]",
    )

    selected = header[1:]
    if not selected:
        raise ValueError(
            f"TRAIN selected-feature file retained zero features: {train_path}"
        )

    return train_path, selected


def build_output_filename(source_filename: str, lambda_key: str) -> str:
    
    stem = Path(source_filename).stem

    if stem.endswith("_Z-score"):
        stem = re.sub(r"_Z-score$", "_Zscore", stem)
    elif stem.endswith("_zscore"):
        stem = re.sub(r"_zscore$", "_Zscore", stem)
    elif stem.endswith("_Zscore"):
        pass
    else:
        raise ValueError(
            "Configured source filename must end with '_Z-score.csv', "
            "'_zscore.csv', or '_Zscore.csv': "
            f"{source_filename}"
        )

    return (
        f"{stem}_p_value_Pearson_LASSO_"
        f"{LAMBDA_SUFFIX[lambda_key]}.csv"
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_selected_values(
    df: pd.DataFrame,
    selected_features: List[str],
    context: str,
) -> Tuple[int, int, int]:
    
    n_non_numeric = 0
    n_nan = 0
    n_infinite = 0
    problems = []

    for feature in selected_features:
        original = df[feature]
        numeric = pd.to_numeric(original, errors="coerce")

        original_missing = original.isna()
        converted_missing = numeric.isna()
        non_numeric_mask = converted_missing & ~original_missing

        current_non_numeric = int(non_numeric_mask.sum())
        current_nan = int(original_missing.sum())

        finite_mask = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        current_infinite = int((~finite_mask & ~converted_missing.to_numpy()).sum())

        n_non_numeric += current_non_numeric
        n_nan += current_nan
        n_infinite += current_infinite

        if current_non_numeric or current_nan or current_infinite:
            problems.append(
                (
                    feature,
                    current_non_numeric,
                    current_nan,
                    current_infinite,
                )
            )

    if STRICT_NUMERIC_AND_FINITE_CHECK and problems:
        preview = "\n".join(
            f"  - {feature}: non_numeric={nn}, NaN={na}, inf={inf}"
            for feature, nn, na, inf in problems[:30]
        )
        raise ValueError(
            f"{context}: selected features contain invalid values.\n"
            f"Affected features: {len(problems)}\n{preview}"
        )

    return n_non_numeric, n_nan, n_infinite



def validate_configuration() -> None:
    if set(FEATURE_BLOCK_ORDER) != set(TRAIN_FILES):
        raise RuntimeError(
            "FEATURE_BLOCK_ORDER and TRAIN_FILES contain different feature blocks."
        )

    if set(FEATURE_BLOCK_ORDER) != set(FEATURE_LAMBDA):
        raise RuntimeError(
            "FEATURE_BLOCK_ORDER and FEATURE_LAMBDA contain different feature blocks."
        )

    for feature_block in FEATURE_BLOCK_ORDER:
        lambda_key = FEATURE_LAMBDA[feature_block]
        if lambda_key not in LAMBDA_KEYS:
            raise RuntimeError(
                f"Unsupported lambda key for {feature_block}: {lambda_key}"
            )
        if lambda_key not in TRAIN_FILES[feature_block]:
            raise RuntimeError(
                f"TRAIN_FILES[{feature_block!r}] does not contain configured "
                f"lambda {lambda_key!r}."
            )

    if len(COHORTS) != 2:
        raise RuntimeError(f"Expected 2 cohorts, configured {len(COHORTS)}.")

    cohort_names = [x["name"] for x in COHORTS]
    if len(cohort_names) != len(set(cohort_names)):
        raise RuntimeError("Duplicate cohort names detected in COHORTS.")

    for cohort in COHORTS:
        configured = set(cohort["files"])
        expected = set(FEATURE_BLOCK_ORDER)
        if configured != expected:
            missing = sorted(expected - configured)
            extra = sorted(configured - expected)
            raise RuntimeError(
                f"Cohort {cohort['name']} has wrong feature-block mapping. "
                f"Missing={missing}, extra={extra}"
            )



def preflight_check() -> Tuple[Dict[Tuple[str, str], dict], pd.DataFrame]:
    print("\n" + "=" * 120)
    print("PREFLIGHT CHECK")
    print("=" * 120)

    validate_configuration()

    train_sets: Dict[Tuple[str, str], dict] = {}
    preflight_rows = []

    for feature_block in FEATURE_BLOCK_ORDER:
        lambda_key = FEATURE_LAMBDA[feature_block]
        train_path, selected = get_train_selected_features(
            feature_block,
            lambda_key,
        )

        train_sets[(feature_block, lambda_key)] = {
            "path": train_path,
            "features": selected,
        }

        preflight_rows.append(
            {
                "record_type": "TRAIN",
                "cohort": "Internal_Train",
                "feature_block": feature_block,
                "lambda": lambda_key,
                "path": str(train_path),
                "exists": True,
                "n_selected_features": len(selected),
                "n_source_columns": np.nan,
                "n_missing_selected_features": 0,
                "status": "OK",
            }
        )

        print(
            f"[TRAIN OK] {feature_block:13s} | {lambda_key:10s} | "
            f"selected={len(selected):4d}"
        )

    for cohort in COHORTS:
        cohort_name = cohort["name"]
        source_dir = cohort["source_dir"]

        print("\n" + "-" * 120)
        print(f"Checking cohort: {cohort_name}")
        print(f"Source dir      : {source_dir}")

        for feature_block in FEATURE_BLOCK_ORDER:
            lambda_key = FEATURE_LAMBDA[feature_block]
            source_path = source_dir / cohort["files"][feature_block]
            header, _ = read_raw_header(
                source_path,
                description=f"SOURCE [{cohort_name} | {feature_block}]",
            )
            source_columns = set(header)

            selected = train_sets[(feature_block, lambda_key)]["features"]
            missing = [x for x in selected if x not in source_columns]

            preflight_rows.append(
                {
                    "record_type": "SOURCE_COMPATIBILITY",
                    "cohort": cohort_name,
                    "feature_block": feature_block,
                    "lambda": lambda_key,
                    "path": str(source_path),
                    "exists": True,
                    "n_selected_features": len(selected),
                    "n_source_columns": len(header),
                    "n_missing_selected_features": len(missing),
                    "status": "OK" if not missing else "MISSING_FEATURES",
                }
            )

            if missing:
                raise ValueError(
                    f"\nFeature compatibility check failed.\n"
                    f"Cohort       : {cohort_name}\n"
                    f"Feature block: {feature_block}\n"
                    f"Lambda       : {lambda_key}\n"
                    f"Source       : {source_path}\n"
                    f"Missing TRAIN-selected features: {len(missing)}\n"
                    + "\n".join(f"  - {x}" for x in missing[:50])
                )

            print(
                f"[SOURCE OK] {feature_block:13s} | columns={len(header):4d} | "
                f"{lambda_key}=OK"
            )

    preflight_df = pd.DataFrame(preflight_rows)

    expected_train_checks = len(FEATURE_BLOCK_ORDER)
    expected_source_checks = len(COHORTS) * len(FEATURE_BLOCK_ORDER)
    expected_total = expected_train_checks + expected_source_checks

    if len(preflight_df) != expected_total:
        raise RuntimeError(
            f"Unexpected preflight row count: {len(preflight_df)} != {expected_total}"
        )

    print("\n" + "=" * 120)
    print(
        f"PREFLIGHT PASSED: {expected_train_checks} TRAIN feature sets + "
        f"{expected_source_checks} source compatibility checks"
    )
    print("=" * 120)

    return train_sets, preflight_df



def extract_feature_block(
    cohort: dict,
    feature_block: str,
    train_sets: Dict[Tuple[str, str], dict],
) -> List[dict]:
    cohort_name = cohort["name"]
    source_path = cohort["source_dir"] / cohort["files"][feature_block]
    lambda_key = FEATURE_LAMBDA[feature_block]

    print("\n" + "=" * 120)
    print(f"{cohort_name} | {feature_block} | {lambda_key}")
    print("=" * 120)
    print(f"[SOURCE] {source_path}")

    source_df = load_csv_strict(
        source_path,
        description=f"SOURCE [{cohort_name} | {feature_block}]",
    )

    source_id_order = source_df[ID_COLUMN].copy()
    selected = train_sets[(feature_block, lambda_key)]["features"]
    train_path = train_sets[(feature_block, lambda_key)]["path"]

    missing = [x for x in selected if x not in source_df.columns]
    if missing:
        raise RuntimeError(
            f"Unexpected post-preflight missing features: {missing[:30]}"
        )

    n_non_numeric, n_nan, n_infinite = validate_selected_values(
        source_df,
        selected,
        context=f"[{cohort_name} | {feature_block} | {lambda_key}]",
    )

    output_df = source_df[[ID_COLUMN] + selected].copy()

    expected_columns = [ID_COLUMN] + selected
    if list(output_df.columns) != expected_columns:
        raise RuntimeError(
            f"Column order changed unexpectedly: "
            f"[{cohort_name} | {feature_block} | {lambda_key}]"
        )

    if not output_df[ID_COLUMN].equals(source_id_order):
        raise RuntimeError(
            f"ID/sample order changed unexpectedly: "
            f"[{cohort_name} | {feature_block} | {lambda_key}]"
        )

    output_dir = cohort["output_root"]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = build_output_filename(
        cohort["files"][feature_block],
        lambda_key,
    )
    output_path = output_dir / output_filename

    if output_path.exists() and not OVERWRITE_OUTPUTS:
        raise FileExistsError(
            f"Output already exists and OVERWRITE_OUTPUTS=False:\n{output_path}"
        )

    output_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    saved_header, _ = read_raw_header(
        output_path,
        description="SAVED OUTPUT",
    )

    if saved_header != expected_columns:
        raise RuntimeError(
            f"Saved output header differs from expected TRAIN feature order:\n"
            f"{output_path}"
        )

    saved_rows = len(
        pd.read_csv(
            output_path,
            usecols=[ID_COLUMN],
            dtype={ID_COLUMN: "string"},
            encoding="utf-8-sig",
        )
    )
    if saved_rows != len(output_df):
        raise RuntimeError(
            f"Saved output row count mismatch: {saved_rows} != {len(output_df)}\n"
            f"{output_path}"
        )

    output_hash = sha256_file(output_path)

    print(
        f"[SUCCESS] {lambda_key:10s} | samples={len(output_df):4d} | "
        f"features={len(selected):4d}"
    )
    print(f"[SAVED]   {output_path}")

    return [
        {
            "cohort": cohort_name,
            "feature_block": feature_block,
            "lambda": lambda_key,
            "train_selected_file": str(train_path),
            "source_file": str(source_path),
            "output_file": str(output_path),
            "n_samples": int(len(output_df)),
            "n_selected_features": int(len(selected)),
            "n_output_columns_including_ID": int(output_df.shape[1]),
            "n_non_numeric_selected_values": int(n_non_numeric),
            "n_nan_selected_values": int(n_nan),
            "n_infinite_selected_values": int(n_infinite),
            "first_selected_feature": selected[0],
            "last_selected_feature": selected[-1],
            "output_sha256": output_hash,
            "status": "SUCCESS",
        }
    ]



def save_audits(results: List[dict], preflight_df: pd.DataFrame) -> Tuple[Path, Path]:
    audit_df = pd.DataFrame(results)

    for cohort in COHORTS:
        cohort_name = cohort["name"]
        output_dir = cohort["output_root"]
        output_dir.mkdir(parents=True, exist_ok=True)

        for lambda_key in LAMBDA_KEYS:
            sub_df = audit_df.loc[
                (audit_df["cohort"] == cohort_name)
                & (audit_df["lambda"] == lambda_key)
            ].copy()

            if sub_df.empty:
                continue

            sub_df.to_csv(
                output_dir
                / f"00_{cohort_name}_{lambda_key}_feature_extraction_audit.csv",
                index=False,
                encoding="utf-8-sig",
            )

    global_audit_path = GLOBAL_AUDIT_ROOT / "00_Interal_Test_Origin_Pre_feature_extraction_audit.csv"
    preflight_path = GLOBAL_AUDIT_ROOT / "00_Interal_Test_Origin_Pre_preflight_check.csv"

    GLOBAL_AUDIT_ROOT.mkdir(parents=True, exist_ok=True)

    audit_df.to_csv(
        global_audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    preflight_df.to_csv(
        preflight_path,
        index=False,
        encoding="utf-8-sig",
    )

    return global_audit_path, preflight_path



def final_validation(results: List[dict]) -> None:
    expected = len(COHORTS) * len(FEATURE_BLOCK_ORDER)

    if len(results) != expected:
        raise RuntimeError(
            f"Unexpected successful output count: {len(results)} != {expected}"
        )

    result_df = pd.DataFrame(results)

    if result_df["output_file"].duplicated().any():
        dups = result_df.loc[
            result_df["output_file"].duplicated(keep=False),
            "output_file",
        ].tolist()
        raise RuntimeError(f"Duplicate output paths detected: {dups[:20]}")

    if not (result_df["status"] == "SUCCESS").all():
        raise RuntimeError("At least one extraction task did not finish successfully.")

    counts = (
        result_df.groupby(["cohort"])
        .size()
        .rename("n_files")
        .reset_index()
    )

    if not (counts["n_files"] == len(FEATURE_BLOCK_ORDER)).all():
        raise RuntimeError(
            "At least one cohort does not contain the expected number of outputs."
        )

    expected_by_lambda = {
        lambda_key: sum(
            1 for feature_block in FEATURE_BLOCK_ORDER
            if FEATURE_LAMBDA[feature_block] == lambda_key
        )
        for lambda_key in LAMBDA_KEYS
    }

    grouped = (
        result_df.groupby(["cohort", "lambda"])
        .size()
        .rename("n_files")
        .reset_index()
    )

    for cohort in COHORTS:
        cohort_name = cohort["name"]
        for lambda_key, expected_n in expected_by_lambda.items():
            actual_series = grouped.loc[
                (grouped["cohort"] == cohort_name)
                & (grouped["lambda"] == lambda_key),
                "n_files",
            ]
            actual_n = int(actual_series.iloc[0]) if not actual_series.empty else 0
            if actual_n != expected_n:
                raise RuntimeError(
                    f"{cohort_name} | {lambda_key}: "
                    f"expected {expected_n} outputs, got {actual_n}."
                )



def main() -> None:
    print("=" * 120)
    print("Extract target-cohort features using Internal TRAIN p-value + Pearson + LASSO selections")
    print("=" * 120)
    print("Rules:")
    print("  1. No target cohort is re-screened.")
    print("  2. No target cohort is re-Z-scored.")
    print("  3. TRAIN selected feature names define the target columns.")
    print("  4. TRAIN feature order is preserved exactly.")
    print("  5. Target ID/sample order is preserved exactly.")
    print("  6. Missing features, duplicate IDs/headers, or invalid selected values stop the run.")
    print()
    print(f"Expected cohorts       : {len(COHORTS)}")
    print(f"Feature blocks/cohort : {len(FEATURE_BLOCK_ORDER)}")
    print(f"Lambda rules available: {len(LAMBDA_KEYS)}")
    print("Configured feature -> lambda:")
    for feature_block in FEATURE_BLOCK_ORDER:
        print(f"  {feature_block:13s} -> {FEATURE_LAMBDA[feature_block]}")
    print(
        f"Expected output CSVs  : "
        f"{len(COHORTS) * len(FEATURE_BLOCK_ORDER)}"
    )

    try:
        train_sets, preflight_df = preflight_check()

        results: List[dict] = []

        for cohort in COHORTS:
            print("\n\n" + "#" * 120)
            print(f"PROCESS COHORT: {cohort['name']}")
            print("#" * 120)

            for feature_block in FEATURE_BLOCK_ORDER:
                block_results = extract_feature_block(
                    cohort=cohort,
                    feature_block=feature_block,
                    train_sets=train_sets,
                )
                results.extend(block_results)

        final_validation(results)
        global_audit_path, preflight_path = save_audits(results, preflight_df)

        print("\n" + "=" * 120)
        print("ALL FEATURE EXTRACTIONS COMPLETED SUCCESSFULLY")
        print("=" * 120)
        print(f"Successful data files : {len(results)} / {len(COHORTS) * len(FEATURE_BLOCK_ORDER)}")
        print(f"Global audit          : {global_audit_path}")
        print(f"Preflight audit       : {preflight_path}")
        print("\nPer cohort output root (no lambda subfolders):")
        for cohort in COHORTS:
            print(f"  {cohort['name']}: {cohort['output_root']}")
        print("=" * 120)

    except Exception:
        print("\n" + "!" * 120)
        print("PROGRAM STOPPED DUE TO AN ERROR")
        print("No source CSV is modified by this script.")
        print("Check the traceback below; correct the path/column/data issue and rerun.")
        print("!" * 120)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
