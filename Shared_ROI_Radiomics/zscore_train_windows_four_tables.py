import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)






from pathlib import Path
import json
import math
import sys

import numpy as np
import pandas as pd






INPUT_DIR = Path(
    _path_os.environ.get("ANEUDSAPILOT_ZSCORE_TRAIN_DIR", _path_os.path.join(_RESEARCH_ROOT, "Data", "Max_ROI_2D_CUT", "2D_CUT", "Interal", "Train_val", "Origin", "Data", "Train"))
)

OUTPUT_DIR = INPUT_DIR / "Z-score"
MEAN_STD_DIR = OUTPUT_DIR / "mean_std"

FILES = {
    "2D_computer_value": {
        "input": INPUT_DIR / "Interal_Train_Origin_2D_computer_value.csv",
        "output": OUTPUT_DIR / "Interal_Train_Origin_2D_computer_value_Zscore.csv",
        "parameter": MEAN_STD_DIR / "mean_std_2D_computer_value.csv",
        "mode": "all_after_id",
    },

    "2D_radiomics": {
        "input": INPUT_DIR / "Interal_Train_Origin_2D_radiomics.csv",
        "output": OUTPUT_DIR / "Interal_Train_Origin_2D_radiomics_Zscore.csv",
        "parameter": MEAN_STD_DIR / "mean_std_2D_radiomics.csv",
        "mode": "all_after_id",
    },

    "3D_rad_features": {
        "input": INPUT_DIR / "Interal_Train_Origin_3D_rad_features.csv",
        "output": OUTPUT_DIR / "Interal_Train_Origin_3D_rad_features_Zscore.csv",
        "parameter": MEAN_STD_DIR / "mean_std_3D_rad_features.csv",
        "mode": "all_after_id",
    },

    "clinic": {
        "input": INPUT_DIR / "Interal_Train_Origin_clinic.csv",
        "output": OUTPUT_DIR / "Interal_Train_Origin_clinic_Zscore.csv",
        "parameter": MEAN_STD_DIR / "mean_std_clinic_age.csv",
        "mode": "only_age",
    },
}

ID_COLUMN = "ID"
AGE_COLUMN = "age"

STD_DDOF = 0


MEAN_ATOL = 1e-10
STD_ATOL = 1e-10






def fail(message):
    raise RuntimeError("\n[FATAL] " + str(message))


def normalize_id(value):

    s = str(value).strip()
    lower = s.lower()

    if lower.endswith(".nii.gz"):
        s = s[:-7]
    elif lower.endswith(".nii"):
        s = s[:-4]

    return s.strip()


def validate_id(df, table_name):

    if ID_COLUMN not in df.columns:
        fail(
            f"{table_name} does not contain '{ID_COLUMN}' column. First 10 column names: {df.columns.tolist()[:10]}"
        )

    if df.columns[0] != ID_COLUMN:
        fail(
            f"{table_name} The first column must be '{ID_COLUMN}'; found '{df.columns[0]}'。"
        )

    ids = df[ID_COLUMN].map(normalize_id)

    if ids.eq("").any():
        fail(f'{table_name} contains empty IDs.')

    duplicated = ids[ids.duplicated(keep=False)]

    if not duplicated.empty:
        examples = sorted(duplicated.unique().tolist())[:20]
        fail(
            f'{table_name} contains duplicate IDs; count: {duplicated.nunique()} entries. Examples: {examples}'
        )


def strict_numeric(df, feature, table_name):

    original = df[feature]

    numeric = pd.to_numeric(
        original,
        errors="coerce"
    )

    invalid_conversion = (
        numeric.isna()
        & ~original.isna()
    )

    if invalid_conversion.any():
        examples = (
            original[invalid_conversion]
            .astype(str)
            .head(10)
            .tolist()
        )

        fail(
            f"{table_name} feature '{feature}' contains nonnumeric values. Examples: {examples}"
        )

    if numeric.isna().any():
        fail(
            f"{table_name} feature '{feature}' contains {int(numeric.isna().sum())} missing values."
        )

    x = numeric.to_numpy(dtype=np.float64)

    if not np.isfinite(x).all():
        fail(
            f"{table_name} feature '{feature}' contains NaN or Inf."
        )

    return x


def get_standardized_features(df, mode, table_name):

    if mode == "all_after_id":
        features = df.columns[1:].tolist()

        if len(features) == 0:
            fail(
                f'{table_name} has no feature columns after ID.'
            )

        return features

    if mode == "only_age":
        if AGE_COLUMN not in df.columns:
            fail(
                f"{table_name} does not contain '{AGE_COLUMN}'. Current column names: {df.columns.tolist()}"
            )

        return [AGE_COLUMN]

    fail(f'Unknown processing mode: {mode}')






def process_one_table(
    table_key,
    input_path,
    output_path,
    parameter_path,
    mode,
):

    print("\n" + "=" * 110)
    print(f"[Processing] {table_key}")
    print(f"Input : {input_path}")
    print(f"Output: {output_path}")
    print("=" * 110)

    if not input_path.exists():
        fail(
            f'Input file not found:\n{input_path}'
        )

    df = pd.read_csv(
        input_path,
        low_memory=False
    )

    if df.empty:
        fail(
            f'Input file is empty:\n{input_path}'
        )

    validate_id(
        df,
        table_key
    )

    feature_columns = get_standardized_features(
        df,
        mode,
        table_key
    )



    zdf = df.copy(deep=True)

    parameter_records = []
    validation_records = []
    zero_variance_features = []

    for index, feature in enumerate(
        feature_columns,
        start=1
    ):

        x = strict_numeric(
            df,
            feature,
            table_key
        )

        mean_value = float(
            np.mean(x)
        )













        is_constant = bool(
            np.all(x == x[0])
        )

        if is_constant:

            std_value = 0.0
            variance_value = 0.0

            z = np.zeros_like(
                x,
                dtype=np.float64
            )

            status = "ZERO_VARIANCE"

            zero_variance_features.append(
                feature
            )

        else:

            std_value = float(
                np.std(
                    x,
                    ddof=STD_DDOF
                )
            )

            variance_value = float(
                np.var(
                    x,
                    ddof=STD_DDOF
                )
            )

            if (
                not np.isfinite(std_value)
                or std_value <= 0
            ):
                fail(
                    f"{table_key} feature '{feature}' std={std_value}; Z-scoring cannot proceed safely."
                )

            z = (
                x - mean_value
            ) / std_value

            status = "OK"

        zdf[feature] = z





        min_value = float(
            np.min(x)
        )

        max_value = float(
            np.max(x)
        )

        median_value = float(
            np.median(x)
        )





        z_mean = float(
            np.mean(z)
        )

        z_std = float(
            np.std(
                z,
                ddof=STD_DDOF
            )
        )

        z_min = float(
            np.min(z)
        )

        z_max = float(
            np.max(z)
        )

        if is_constant:

            validation_status = (
                "PASS_ZERO_VARIANCE"
                if np.all(z == 0.0)
                else "FAIL"
            )

        else:

            mean_ok = math.isclose(
                z_mean,
                0.0,
                rel_tol=0.0,
                abs_tol=MEAN_ATOL,
            )

            std_ok = math.isclose(
                z_std,
                1.0,
                rel_tol=0.0,
                abs_tol=STD_ATOL,
            )

            validation_status = (
                "PASS"
                if mean_ok and std_ok
                else "FAIL"
            )

        parameter_records.append({
            "table": table_key,
            "source_file": input_path.name,
            "feature": feature,
            "n_train": int(len(x)),
            "mean_train": mean_value,
            "std_train_ddof0": std_value,
            "variance_train_ddof0": variance_value,
            "median_train": median_value,
            "min_train": min_value,
            "max_train": max_value,
            "ddof": STD_DDOF,
            "formula":
                "(x - mean_train) / std_train_ddof0",
            "status": status,
        })

        validation_records.append({
            "table": table_key,
            "feature": feature,
            "original_status": status,
            "zscore_mean_train": z_mean,
            "zscore_std_train_ddof0": z_std,
            "zscore_min_train": z_min,
            "zscore_max_train": z_max,
            "validation_status": validation_status,
        })

        if (
            index == 1
            or index % 200 == 0
            or index == len(feature_columns)
        ):
            print(
                f"  Progress: "
                f"{index:>4}/{len(feature_columns)} | "
                f"{feature} | "
                f"{status}"
            )





    if zdf.shape != df.shape:
        fail(
            f'{table_key} Shape changed after Z-scoring: {df.shape} -> {zdf.shape}'
        )

    if (
        zdf.columns.tolist()
        != df.columns.tolist()
    ):
        fail(
            f'{table_key} Column names or order changed after Z-scoring.'
        )

    if not zdf[ID_COLUMN].astype(str).equals(
        df[ID_COLUMN].astype(str)
    ):
        fail(
            f'{table_key} IDs changed after Z-scoring.'
        )


    if mode == "only_age":

        untouched_columns = [
            c
            for c in df.columns
            if c != AGE_COLUMN
        ]

        for col in untouched_columns:

            before = df[col]
            after = zdf[col]

            equal_mask = (
                (before == after)
                | (
                    before.isna()
                    & after.isna()
                )
            )

            if not bool(equal_mask.all()):
                fail(
                    f" Unexpected change to clinical column '{col}' was changed."
                )

    parameter_df = pd.DataFrame(
        parameter_records
    )

    validation_df = pd.DataFrame(
        validation_records
    )

    failed = validation_df[
        validation_df["validation_status"]
        == "FAIL"
    ]

    if not failed.empty:
        examples = (
            failed["feature"]
            .head(20)
            .tolist()
        )

        fail(
            f'{table_key} contains {len(failed)} features failed post-standardization validation. Examples: {examples}'
        )





    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    parameter_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    zdf.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.15g",
    )

    parameter_df.to_csv(
        parameter_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )





    saved = pd.read_csv(
        output_path,
        low_memory=False
    )

    if saved.shape != zdf.shape:
        fail(
            f'{table_key} Unexpected shape after reloading the saved file: expected={zdf.shape}, actual={saved.shape}'
        )

    if (
        saved.columns.tolist()
        != zdf.columns.tolist()
    ):
        fail(
            f'{table_key} Column structure changed after saving.'
        )

    original_ids = (
        df[ID_COLUMN]
        .map(normalize_id)
        .tolist()
    )

    saved_ids = (
        saved[ID_COLUMN]
        .map(normalize_id)
        .tolist()
    )

    if original_ids != saved_ids:
        fail(
            f'{table_key} ID values or order changed after saving.'
        )

    print(
        f"[PASS] {table_key}: "
        f"rows={len(df)}, "
        f"standardized_features={len(feature_columns)}, "
        f"zero_variance={len(zero_variance_features)}"
    )

    if zero_variance_features:

        print(
            "[ZERO_VARIANCE]"
        )

        for feature in zero_variance_features:
            print(
                f"  - {feature}"
            )

    return {
        "table": table_key,
        "input_rows": len(df),
        "input_columns": len(df.columns),
        "n_features": len(feature_columns),
        "n_zero_variance":
            len(zero_variance_features),
        "zero_variance_features":
            zero_variance_features,
        "parameter_df": parameter_df,
        "validation_df": validation_df,
        "output_path": output_path,
        "parameter_path": parameter_path,
    }






def main():

    print("=" * 110)
    print("TRAIN Z-SCORE STANDARDIZATION")
    print("mean/std source : Train only")
    print("std definition  : population std, ddof=0")
    print("=" * 110)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MEAN_STD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )





    id_sets = {}
    row_counts = {}

    for table_key, cfg in FILES.items():

        path = cfg["input"]

        if not path.exists():
            fail(
                f'Input file not found:\n{path}'
            )

        df = pd.read_csv(
            path,
            low_memory=False
        )

        if df.empty:
            fail(
                f'Input table is empty:\n{path}'
            )

        validate_id(
            df,
            table_key
        )

        id_sets[table_key] = set(
            df[ID_COLUMN]
            .map(normalize_id)
        )

        row_counts[table_key] = len(df)

    reference_key = next(
        iter(id_sets)
    )

    reference_ids = id_sets[
        reference_key
    ]

    for table_key, ids in id_sets.items():

        if ids != reference_ids:

            missing = sorted(
                reference_ids - ids
            )

            extra = sorted(
                ids - reference_ids
            )

            fail(
                f'ID sets differ across the four training tables.\nReference={reference_key}\ncurrent={table_key}\nmissing={len(missing)}\nextra={len(extra)}\nmissing_examples={missing[:10]}\nextra_examples={extra[:10]}'
            )

    print(
        f"[Precheck PASS] "
        f"Four Train tables share exactly "
        f"{len(reference_ids)} cases."
    )





    results = []

    for table_key, cfg in FILES.items():

        result = process_one_table(
            table_key=table_key,
            input_path=cfg["input"],
            output_path=cfg["output"],
            parameter_path=cfg["parameter"],
            mode=cfg["mode"],
        )

        results.append(
            result
        )





    all_parameters = pd.concat(
        [
            r["parameter_df"]
            for r in results
        ],
        axis=0,
        ignore_index=True,
    )

    all_validation = pd.concat(
        [
            r["validation_df"]
            for r in results
        ],
        axis=0,
        ignore_index=True,
    )

    all_parameters_csv = (
        MEAN_STD_DIR
        / "mean_std_ALL_Train_features.csv"
    )

    all_parameters_json = (
        MEAN_STD_DIR
        / "mean_std_ALL_Train_features.json"
    )

    validation_csv = (
        MEAN_STD_DIR
        / "Zscore_validation_report.csv"
    )

    zero_variance_csv = (
        MEAN_STD_DIR
        / "ZERO_VARIANCE_features.csv"
    )

    summary_csv = (
        MEAN_STD_DIR
        / "Zscore_process_summary.csv"
    )

    all_parameters.to_csv(
        all_parameters_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )

    all_validation.to_csv(
        validation_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )





    zero_df = all_parameters[
        all_parameters["status"]
        == "ZERO_VARIANCE"
    ].copy()

    if len(zero_df) > 0:

        zero_df[
            "recommended_action"
        ] = (
            "remove_before_feature_selection"
        )

    else:

        zero_df[
            "recommended_action"
        ] = pd.Series(dtype=str)

    zero_df.to_csv(
        zero_variance_csv,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )






    json_data = {
        "metadata": {
            "source_dataset":
                "Train",
            "n_train":
                len(reference_ids),
            "zscore_formula":
                "(x - mean_train) / std_train_ddof0",
            "std_ddof":
                STD_DDOF,
            "zero_variance_policy":
                (
                    "std=0; transformed value=0; "
                    "recommended removal before feature selection"
                ),
        },
        "tables": {},
    }

    for result in results:

        table_parameters = {}

        for _, row in (
            result["parameter_df"]
            .iterrows()
        ):

            table_parameters[
                row["feature"]
            ] = {
                "mean_train":
                    float(row["mean_train"]),
                "std_train_ddof0":
                    float(row["std_train_ddof0"]),
                "status":
                    str(row["status"]),
            }

        json_data["tables"][
            result["table"]
        ] = {
            "parameters":
                table_parameters
        }

    with all_parameters_json.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            json_data,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )





    summary_records = []

    for result in results:

        summary_records.append({
            "table":
                result["table"],
            "input_rows":
                result["input_rows"],
            "input_columns":
                result["input_columns"],
            "standardized_features":
                result["n_features"],
            "regular_features":
                (
                    result["n_features"]
                    - result["n_zero_variance"]
                ),
            "zero_variance_features":
                result["n_zero_variance"],
            "output_file":
                str(result["output_path"]),
            "parameter_file":
                str(result["parameter_path"]),
            "status":
                "PASS",
        })

    pd.DataFrame(
        summary_records
    ).to_csv(
        summary_csv,
        index=False,
        encoding="utf-8-sig",
    )

    total_features = sum(
        r["n_features"]
        for r in results
    )

    total_zero = sum(
        r["n_zero_variance"]
        for r in results
    )

    total_regular = (
        total_features
        - total_zero
    )

    print("\n" + "=" * 110)
    print("Z-SCORE COMPLETED SUCCESSFULLY")
    print("=" * 110)

    print(
        f"Train cases                  : "
        f"{len(reference_ids)}"
    )

    print(
        f"Standardized features        : "
        f"{total_features}"
    )

    print(
        f"Regular Z-score features     : "
        f"{total_regular}"
    )

    print(
        f"Zero-variance features       : "
        f"{total_zero}"
    )

    print(
        f"std ddof                     : "
        f"{STD_DDOF}"
    )

    print()

    for result in results:

        print(
            f"{result['table']:<20} : "
            f"features={result['n_features']}, "
            f"zero_variance={result['n_zero_variance']}"
        )

    print()

    print(
        f"Z-score output folder : "
        f"{OUTPUT_DIR}"
    )

    print(
        f"mean/std folder       : "
        f"{MEAN_STD_DIR}"
    )

    print(
        f"All mean/std CSV      : "
        f"{all_parameters_csv}"
    )

    print(
        f"All mean/std JSON     : "
        f"{all_parameters_json}"
    )

    print(
        f"Validation report     : "
        f"{validation_csv}"
    )

    print(
        f"Zero-variance report  : "
        f"{zero_variance_csv}"
    )

    print(
        f"Process summary       : "
        f"{summary_csv}"
    )

    print("=" * 110)

    if total_zero > 0:
        print(
            '\n[IMPORTANT] Zero-variance features detected. Consider removing them before p-value, correlation, and LASSO feature selection.'
        )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(
            str(exc),
            file=sys.stderr
        )
        sys.exit(1)
