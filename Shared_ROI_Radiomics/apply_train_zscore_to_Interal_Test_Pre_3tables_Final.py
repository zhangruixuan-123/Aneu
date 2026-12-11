import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)






from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd






TEST_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre')
)

TRAIN_MEAN_STD_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Train', 'Origin', 'Data', 'Train', 'Z-score', 'mean_std')
)

FILES = {
    "2D_computer_value": {
        "input": (
            TEST_DIR
            / "Interal_Test_Pre_2D_computer_value_Final.csv"
        ),
        "parameter": (
            TRAIN_MEAN_STD_DIR
            / "mean_std_2D_computer_value.csv"
        ),
        "output": (
            TEST_DIR
            / "Interal_Test_Pre_2D_computer_value_Final_zscore.csv"
        ),
    },

    "2D_radiomics": {
        "input": (
            TEST_DIR
            / "Interal_Test_Pre_2D_radiomics_Final.csv"
        ),
        "parameter": (
            TRAIN_MEAN_STD_DIR
            / "mean_std_2D_radiomics.csv"
        ),
        "output": (
            TEST_DIR
            / "Interal_Test_Pre_2D_radiomics_Final_zscore.csv"
        ),
    },

    "3D_radiomics": {
        "input": (
            TEST_DIR
            / "Interal_Test_Pre_3D_radiomics_Final.csv"
        ),
        "parameter": (
            TRAIN_MEAN_STD_DIR
            / "mean_std_3D_rad_features.csv"
        ),
        "output": (
            TEST_DIR
            / "Interal_Test_Pre_3D_radiomics_Final_zscore.csv"
        ),
    },
}

ID_COLUMN = "ID"

MEAN_COLUMN = "mean_train"
STD_COLUMN = "std_train_ddof0"
STATUS_COLUMN = "status"
FEATURE_COLUMN = "feature"

STATUS_OK = "OK"
STATUS_ZERO_VARIANCE = "ZERO_VARIANCE"
ALLOWED_STATUS = {
    STATUS_OK,
    STATUS_ZERO_VARIANCE,
}


STD_DDOF = 0


ZERO_STD_TOL = 1e-15


OVERWRITE_OUTPUT = False


ID_COMPARISON_CSV = (
    TEST_DIR
    / "00_Interal_Test_Pre_Zscore_ID_comparison.csv"
)

DESCRIPTIVE_CSV = (
    TEST_DIR
    / "00_Interal_Test_Pre_Zscore_descriptive_report.csv"
)

SUMMARY_CSV = (
    TEST_DIR
    / "00_Interal_Test_Pre_Zscore_process_summary.csv"
)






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
        examples = sorted(
            duplicated.unique().tolist()
        )[:20]

        fail(
            f'{table_name} contains duplicate IDs; count: {duplicated.nunique()} entries. Examples: {examples}'
        )


def strict_numeric(df, feature, table_name):

    original = df[feature]

    numeric = pd.to_numeric(
        original,
        errors="coerce",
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

    x = numeric.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(x).all():
        fail(
            f"{table_name} feature '{feature}' contains NaN or Inf."
        )

    return x






def load_train_parameters(
    parameter_path,
    table_name,
):

    if not parameter_path.exists():
        fail(
            f'{table_name} Training parameter file not found:\n{parameter_path}'
        )

    params = pd.read_csv(
        parameter_path,
        low_memory=False,
    )

    if params.empty:
        fail(
            f'{table_name} Training parameter file is empty:\n{parameter_path}'
        )

    required_columns = {
        FEATURE_COLUMN,
        MEAN_COLUMN,
        STD_COLUMN,
        STATUS_COLUMN,
    }

    missing_columns = (
        required_columns
        - set(params.columns)
    )

    if missing_columns:
        fail(
            f'{table_name} Training parameter file is missing required columns: {sorted(missing_columns)}'
        )

    params = params.copy()

    params[FEATURE_COLUMN] = (
        params[FEATURE_COLUMN]
        .astype(str)
        .str.strip()
    )

    params[STATUS_COLUMN] = (
        params[STATUS_COLUMN]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if params[FEATURE_COLUMN].eq("").any():
        fail(
            f'{table_name} Training parameter table contains empty feature names.'
        )

    duplicated = params[
        params[FEATURE_COLUMN].duplicated(
            keep=False
        )
    ]

    if not duplicated.empty:
        examples = (
            duplicated[FEATURE_COLUMN]
            .drop_duplicates()
            .head(20)
            .tolist()
        )

        fail(
            f'{table_name} Training parameter table contains duplicate features. Examples: {examples}'
        )

    unknown_status = sorted(
        set(params[STATUS_COLUMN])
        - ALLOWED_STATUS
    )

    if unknown_status:
        fail(
            f'{table_name} Training parameter table contains an unknown status: {unknown_status}'
        )

    params[MEAN_COLUMN] = pd.to_numeric(
        params[MEAN_COLUMN],
        errors="raise",
    )

    params[STD_COLUMN] = pd.to_numeric(
        params[STD_COLUMN],
        errors="raise",
    )

    mean_array = params[
        MEAN_COLUMN
    ].to_numpy(dtype=np.float64)

    std_array = params[
        STD_COLUMN
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(mean_array).all():
        fail(
            f'{table_name} Training mean_train contains NaN or Inf.'
        )

    if not np.isfinite(std_array).all():
        fail(
            f'{table_name} Training std_train_ddof0 contains NaN or Inf.'
        )

    if (std_array < 0).any():
        fail(
            f'{table_name} Training parameters contain negative standard deviations.'
        )





    zero_rows = (
        params[STATUS_COLUMN]
        == STATUS_ZERO_VARIANCE
    )

    ok_rows = (
        params[STATUS_COLUMN]
        == STATUS_OK
    )

    bad_zero = params[
        zero_rows
        & (
            params[STD_COLUMN].abs()
            > ZERO_STD_TOL
        )
    ]

    if not bad_zero.empty:
        examples = (
            bad_zero[
                [FEATURE_COLUMN, STD_COLUMN]
            ]
            .head(20)
            .to_dict("records")
        )

        fail(
            f'{table_name} Training status is ZERO_VARIANCE but std_train_ddof0 is nonzero. Examples: {examples}'
        )

    bad_ok = params[
        ok_rows
        & (
            params[STD_COLUMN]
            <= ZERO_STD_TOL
        )
    ]

    if not bad_ok.empty:
        examples = (
            bad_ok[
                [FEATURE_COLUMN, STD_COLUMN]
            ]
            .head(20)
            .to_dict("records")
        )

        fail(
            f'{table_name} Training status is OK but std_train_ddof0 <= 0. Examples: {examples}'
        )

    return params






def validate_feature_mapping(
    df,
    params,
    table_name,
):

    feature_columns = (
        df.columns[1:].tolist()
    )

    if len(feature_columns) == 0:
        fail(
            f'{table_name} has no feature columns after ID.'
        )

    if len(feature_columns) != len(
        set(feature_columns)
    ):
        duplicated = (
            pd.Series(feature_columns)[
                pd.Series(
                    feature_columns
                ).duplicated(keep=False)
            ]
            .drop_duplicates()
            .tolist()
        )

        fail(
            f'{table_name} The input table has duplicate feature columns. Examples: {duplicated[:20]}'
        )

    parameter_features = (
        params[FEATURE_COLUMN]
        .tolist()
    )

    input_set = set(feature_columns)
    parameter_set = set(
        parameter_features
    )

    missing_parameters = sorted(
        input_set - parameter_set
    )

    extra_parameters = sorted(
        parameter_set - input_set
    )

    if missing_parameters:
        fail(
            f'{table_name} contains {len(missing_parameters)} test features have no training parameters. Examples: {missing_parameters[:20]}'
        )

    if extra_parameters:
        fail(
            f'{table_name} Training parameter table contains {len(extra_parameters)} features are absent from the test input. Examples: {extra_parameters[:20]}'
        )

    if len(feature_columns) != len(
        parameter_features
    ):
        fail(
            f'{table_name} Feature counts differ: test={len(feature_columns)}, training parameters={len(parameter_features)}'
        )


    parameter_map = (
        params
        .set_index(FEATURE_COLUMN)
    )

    return (
        feature_columns,
        parameter_map,
    )






def process_one_table(
    table_key,
    input_path,
    parameter_path,
    output_path,
):
    print("\n" + "=" * 110)
    print(f"[Processing] {table_key}")
    print(f"Test input : {input_path}")
    print(f"Train stat : {parameter_path}")
    print(f"Output     : {output_path}")
    print("=" * 110)

    if not input_path.exists():
        fail(
            f'Input file not found:\n{input_path}'
        )

    if output_path.exists() and not OVERWRITE_OUTPUT:
        fail(
            f'The output file exists and overwriting is disabled:\n{output_path}'
        )

    df = pd.read_csv(
        input_path,
        low_memory=False,
    )

    if df.empty:
        fail(
            f'Input file is empty:\n{input_path}'
        )


    validate_id(
        df,
        table_key,
    )


    params = load_train_parameters(
        parameter_path,
        table_key,
    )

    (
        feature_columns,
        parameter_map,
    ) = validate_feature_mapping(
        df,
        params,
        table_key,
    )


    zdf = df.copy(deep=True)

    descriptive_records = []
    zero_variance_features = []

    for index, feature in enumerate(
        feature_columns,
        start=1,
    ):

        x = strict_numeric(
            df,
            feature,
            table_key,
        )

        row = parameter_map.loc[
            feature
        ]

        mean_train = float(
            row[MEAN_COLUMN]
        )

        std_train = float(
            row[STD_COLUMN]
        )

        status = str(
            row[STATUS_COLUMN]
        ).strip().upper()





        if status == STATUS_ZERO_VARIANCE:


            z = np.zeros_like(
                x,
                dtype=np.float64,
            )

            zero_variance_features.append(
                feature
            )

        elif status == STATUS_OK:
            if (
                not math.isfinite(std_train)
                or std_train <= ZERO_STD_TOL
            ):
                fail(
                    f"{table_key} feature '{feature}' has training status OK but std_train_ddof0={std_train}。"
                )

            z = (
                x - mean_train
            ) / std_train

        else:
            fail(
                f"{table_key} feature '{feature}' has an unknown training status: {status!r}。"
            )

        if not np.isfinite(z).all():
            fail(
                f"{table_key} feature '{feature}' contains NaN or Inf after Z-scoring."
            )

        zdf[feature] = z






        descriptive_records.append({
            "table": table_key,
            "feature": feature,
            "train_status": status,
            "mean_train": mean_train,
            "std_train_ddof0": std_train,
            "n_test": int(len(x)),
            "test_original_mean": float(
                np.mean(x)
            ),
            "test_original_std_ddof0": float(
                np.std(
                    x,
                    ddof=STD_DDOF,
                )
            ),
            "test_zscore_mean": float(
                np.mean(z)
            ),
            "test_zscore_std_ddof0": float(
                np.std(
                    z,
                    ddof=STD_DDOF,
                )
            ),
            "test_zscore_min": float(
                np.min(z)
            ),
            "test_zscore_max": float(
                np.max(z)
            ),
            "formula": (
                "0 for TRAIN ZERO_VARIANCE"
                if status == STATUS_ZERO_VARIANCE
                else "(x_test - mean_train) / std_train_ddof0"
            ),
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
                f"Train status={status}"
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


    if not zdf[
        ID_COLUMN
    ].astype(str).equals(
        df[ID_COLUMN].astype(str)
    ):
        fail(
            f'{table_key} IDs changed after Z-scoring.'
        )

    if len(zdf) != len(df):
        fail(
            f'{table_key} The sample count changed after Z-scoring.'
        )


    final_matrix = zdf[
        feature_columns
    ].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(
        final_matrix
    ).all():
        fail(
            f'{table_key} NaN or Inf remains after Z-scoring.'
        )





    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    zdf.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.15g",
    )





    saved = pd.read_csv(
        output_path,
        low_memory=False,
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


    saved_matrix = saved[
        feature_columns
    ].to_numpy(
        dtype=np.float64
    )

    expected_matrix = zdf[
        feature_columns
    ].to_numpy(
        dtype=np.float64
    )

    if not np.allclose(
        saved_matrix,
        expected_matrix,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=False,
    ):
        max_abs_diff = float(
            np.max(
                np.abs(
                    saved_matrix
                    - expected_matrix
                )
            )
        )

        fail(
            f'{table_key} Feature verification after saving failed; max_abs_diff={max_abs_diff}'
        )

    print(
        f"[PASS] {table_key}: "
        f"rows={len(df)}, "
        f"features={len(feature_columns)}, "
        f"Train zero-variance="
        f"{len(zero_variance_features)}"
    )

    if zero_variance_features:
        print("[TRAIN ZERO_VARIANCE -> TEST Z=0]")

        for feature in zero_variance_features:
            print(f"  - {feature}")

    print(f"[SAVED] {output_path}")

    return {
        "table": table_key,
        "input_rows": int(len(df)),
        "input_columns": int(len(df.columns)),
        "n_features": int(
            len(feature_columns)
        ),
        "n_zero_variance": int(
            len(zero_variance_features)
        ),
        "zero_variance_features": (
            zero_variance_features
        ),
        "input_path": input_path,
        "parameter_path": parameter_path,
        "output_path": output_path,
        "descriptive_records": (
            descriptive_records
        ),
        "normalized_ids": (
            df[ID_COLUMN]
            .map(normalize_id)
            .tolist()
        ),
    }






def compare_ids_without_modifying_tables(
    table_data,
):

    keys = list(table_data)

    if not keys:
        return []

    id_sets = {
        key: set(
            table_data[key]
        )
        for key in keys
    }

    records = []

    print("\n" + "=" * 110)
    print("ID COMPARISON — REPORT ONLY")
    print('No cases will be dropped, filled, or reordered.')
    print("=" * 110)

    for current in keys:
        print(
            f"\n[{current}] "
            f"n={len(table_data[current])}"
        )

        for other in keys:
            if current == other:
                continue

            only_current = sorted(
                id_sets[current]
                - id_sets[other]
            )

            missing_current = sorted(
                id_sets[other]
                - id_sets[current]
            )

            print(
                f"  vs {other}: "
                f"only_in_{current}={len(only_current)}, "
                f"missing_from_{current}={len(missing_current)}"
            )

            if only_current:
                print(
                    f"    only_in_{current} examples: "
                    f"{only_current[:10]}"
                )

            if missing_current:
                print(
                    f"    missing_from_{current} examples: "
                    f"{missing_current[:10]}"
                )

            records.append({
                "table": current,
                "compared_with": other,
                "n_ids_current": len(
                    id_sets[current]
                ),
                "n_ids_other": len(
                    id_sets[other]
                ),
                "n_only_in_current": len(
                    only_current
                ),
                "only_in_current_ids": ";".join(
                    only_current
                ),
                "n_missing_from_current": len(
                    missing_current
                ),
                "missing_from_current_ids": ";".join(
                    missing_current
                ),
                "action": (
                    "REPORT_ONLY_NO_DELETE_NO_FILL"
                ),
            })

    return records






def main():
    print("=" * 110)
    print("INTERNAL TEST PRE — APPLY TRAIN-DERIVED Z-SCORE")
    print("mean/std/status source : Internal Training Set only")
    print("Test statistics        : descriptive only")
    print("Cross-table ID mismatch: report only, no deletion/filling")
    print("=" * 110)






    precheck_ids = {}
    precheck_errors = {}

    for table_key, cfg in FILES.items():
        try:
            if not cfg["input"].exists():
                fail(
                    f"Input file not found:\n{cfg['input']}"
                )

            df = pd.read_csv(
                cfg["input"],
                low_memory=False,
            )

            if df.empty:
                fail(
                    f"Input file is empty:\n{cfg['input']}"
                )

            validate_id(
                df,
                table_key,
            )

            precheck_ids[
                table_key
            ] = (
                df[ID_COLUMN]
                .map(normalize_id)
                .tolist()
            )

        except Exception as exc:
            precheck_errors[
                table_key
            ] = str(exc)

            print(
                f"\n[PRECHECK FAIL] "
                f"{table_key}: {exc}"
            )

    id_comparison_records = (
        compare_ids_without_modifying_tables(
            precheck_ids
        )
    )

    TEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(
        id_comparison_records
    ).to_csv(
        ID_COMPARISON_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"\n[ID REPORT SAVED] "
        f"{ID_COMPARISON_CSV}"
    )






    results = []
    errors = []

    for table_key, cfg in FILES.items():
        if table_key in precheck_errors:
            errors.append({
                "table": table_key,
                "error": (
                    precheck_errors[
                        table_key
                    ]
                ),
            })
            continue

        try:
            result = process_one_table(
                table_key=table_key,
                input_path=cfg["input"],
                parameter_path=cfg[
                    "parameter"
                ],
                output_path=cfg["output"],
            )

            results.append(
                result
            )

        except Exception as exc:
            print(
                f"\n[TABLE FAILED] "
                f"{table_key}: {exc}",
                file=sys.stderr,
            )

            errors.append({
                "table": table_key,
                "error": str(exc),
            })





    descriptive_records = []

    for result in results:
        descriptive_records.extend(
            result[
                "descriptive_records"
            ]
        )

    descriptive_df = pd.DataFrame(
        descriptive_records
    )

    descriptive_df.to_csv(
        DESCRIPTIVE_CSV,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )





    summary_records = []

    result_map = {
        r["table"]: r
        for r in results
    }

    error_map = {
        e["table"]: e["error"]
        for e in errors
    }

    for table_key, cfg in FILES.items():
        if table_key in result_map:
            r = result_map[
                table_key
            ]

            summary_records.append({
                "table": table_key,
                "status": "PASS",
                "input_rows": r[
                    "input_rows"
                ],
                "input_columns": r[
                    "input_columns"
                ],
                "standardized_features": r[
                    "n_features"
                ],
                "train_zero_variance_features": r[
                    "n_zero_variance"
                ],
                "zero_variance_feature_names": ";".join(
                    r[
                        "zero_variance_features"
                    ]
                ),
                "input_file": str(
                    r["input_path"]
                ),
                "train_parameter_file": str(
                    r["parameter_path"]
                ),
                "output_file": str(
                    r["output_path"]
                ),
                "error": "",
            })

        else:
            summary_records.append({
                "table": table_key,
                "status": "FAIL",
                "input_rows": "",
                "input_columns": "",
                "standardized_features": "",
                "train_zero_variance_features": "",
                "zero_variance_feature_names": "",
                "input_file": str(
                    cfg["input"]
                ),
                "train_parameter_file": str(
                    cfg["parameter"]
                ),
                "output_file": str(
                    cfg["output"]
                ),
                "error": error_map.get(
                    table_key,
                    "Unknown error",
                ),
            })

    pd.DataFrame(
        summary_records
    ).to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )





    print("\n" + "=" * 110)
    print("TEST Z-SCORE PROCESS SUMMARY")
    print("=" * 110)
    print(
        f'Succeeded: {len(results)} / {len(FILES)}'
    )
    print(
        f'Failed: {len(errors)} / {len(FILES)}'
    )
    print(
        f'ID comparison report:{ID_COMPARISON_CSV}'
    )
    print(
        f'Descriptive test statistics:{DESCRIPTIVE_CSV}'
    )
    print(
        f'Processing summary:{SUMMARY_CSV}'
    )

    print(
        '\nIMPORTANT:\n- No Z-score parameters were recalculated from the test set.\n- No training parameter files were written or overwritten.\n- Training ZERO_VARIANCE features are retained and set to zero in the test set.\n- Post-Z-score test means and standard deviations are descriptive; they need not be 0 and 1.\n- ID differences among the three tables are reported without dropping or filling cases.'
    )

    print("=" * 110)

    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())

    except Exception as exc:
        print(
            str(exc),
            file=sys.stderr,
        )
        sys.exit(1)
