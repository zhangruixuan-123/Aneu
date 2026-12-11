import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)





from pathlib import Path
import traceback

import numpy as np
import pandas as pd






PADDINGS = [1, 2, 3, 4, 5]

ID_COLUMN = "ID"

MEAN_COLUMN = "mean_train"
STD_COLUMN = "std_train_ddof0"

PREFIX_2D = "2D_padding_"
PREFIX_3D = "3D_padding_"

ZERO_STD_TOL = 1e-12
ZERO_VALUE_TOL = 1e-10






TRAIN_2D_MEAN_STD_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Train', 'Origin', '2D_padding', 'Radiomics_Data', 'Train_Z-score', 'mean_std')
)

TRAIN_3D_MEAN_STD_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Train', 'Origin', '3D_padding', 'Radiomics_Data', 'Train_Z-score', 'mean_std')
)






ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT')
)

COHORTS = (
    (
        "Interal_Test_Pre",
        ROOT / "Interal" / "Test" / "Pre",
    ),
    (
        "Waibu_Test_Santaizi_Origin",
        ROOT / "WaibuTest" / "Santai" / "Origin",
    ),
    (
        "Waibu_Test_Santaizi_Pre",
        ROOT / "WaibuTest" / "Santai" / "Pre",
    ),
    (
        "Waibu_Test_Siyuan_Origin",
        ROOT / "WaibuTest" / "Siyuan" / "Origin",
    ),
    (
        "Waibu_Test_Siyuan_Pre",
        ROOT / "WaibuTest" / "Siyuan" / "Pre",
    ),
    (
        "Qianzhan_Interal_Pre",
        ROOT / "Qianzhan" / "Interal" / "Pre",
    ),
    (
        "Qianzhan_Santaizi_Pre",
        ROOT / "Qianzhan" / "Santai" / "Pre",
    ),
)






def load_mean_std(
    path: Path,
    padding: int,
    modality: str,
    prefix: str,
) -> pd.DataFrame:


    if not path.exists():
        raise FileNotFoundError(
            f'\nTraining mean/std file not found:\n{path}'
        )

    stats = pd.read_csv(path)

    required_columns = {
        "padding",
        "feature",
        MEAN_COLUMN,
        STD_COLUMN,
    }

    missing = required_columns - set(stats.columns)

    if missing:
        raise ValueError(
            f'\n[{modality} | padding_{padding}] The mean/std file is missing required columns: {sorted(missing)}\n{path}'
        )

    stats = stats.copy()

    stats["padding"] = (
        stats["padding"]
        .astype(str)
        .str.strip()
    )

    stats["feature"] = (
        stats["feature"]
        .astype(str)
        .str.strip()
    )

    expected_padding = f"padding_{padding}"

    wrong_padding = stats[
        stats["padding"] != expected_padding
    ]

    if not wrong_padding.empty:
        raise ValueError(
            f'\n{path}\nFound a padding marker inconsistent with the current file.'
        )





    stats[MEAN_COLUMN] = pd.to_numeric(
        stats[MEAN_COLUMN],
        errors="raise",
    )

    stats[STD_COLUMN] = pd.to_numeric(
        stats[STD_COLUMN],
        errors="raise",
    )

    if not np.isfinite(
        stats[MEAN_COLUMN].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f'{path}\nmean_train contains NaN or Inf.'
        )

    if not np.isfinite(
        stats[STD_COLUMN].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f'{path}\nstd_train_ddof0 contains NaN or Inf.'
        )

    if (stats[STD_COLUMN] < 0).any():
        raise ValueError(
            f'{path}\nFound negative standard deviations.'
        )





    if stats["feature"].duplicated().any():

        duplicates = (
            stats.loc[
                stats["feature"].duplicated(keep=False),
                "feature"
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f'\n[{modality} | padding_{padding}] Duplicate mean/std features:\n{duplicates[:20]}'
        )












    stats["merged_feature"] = (
        prefix + stats["feature"]
    )

    return stats






def load_merged_table(
    path: Path,
    cohort: str,
    padding: int,
) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f'\n[{cohort} | padding_{padding}] Input file not found:\n{path}'
        )

    df = pd.read_csv(path)

    if df.shape[1] < 2:
        raise ValueError(
            f'\n{path}\nThe file must contain ID and at least one feature.'
        )





    first_col = df.columns[0]

    if first_col != ID_COLUMN:

        print(
            f"[INFO] The first column '{first_col}' was renamed to '{ID_COLUMN}'"
        )

        df = df.rename(
            columns={first_col: ID_COLUMN}
        )

    df[ID_COLUMN] = (
        df[ID_COLUMN]
        .astype(str)
        .str.strip()
    )





    if (df[ID_COLUMN] == "").any():
        raise ValueError(
            f'\n[{cohort} | padding_{padding}] Empty IDs found.'
        )

    if df[ID_COLUMN].duplicated().any():

        duplicates = (
            df.loc[
                df[ID_COLUMN].duplicated(keep=False),
                ID_COLUMN
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f'\n[{cohort} | padding_{padding}] Duplicate IDs found:\n{duplicates[:20]}'
        )





    if df.columns.duplicated().any():

        duplicate_columns = (
            pd.Series(
                df.columns[
                    df.columns.duplicated()
                ]
            )
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f'\n[{cohort} | padding_{padding}] Duplicate column names found:\n{duplicate_columns[:20]}'
        )

    return df






def validate_feature_mapping(
    df: pd.DataFrame,
    stats_2d: pd.DataFrame,
    stats_3d: pd.DataFrame,
    cohort: str,
    padding: int,
):

    expected_2d = stats_2d[
        "merged_feature"
    ].tolist()

    expected_3d = stats_3d[
        "merged_feature"
    ].tolist()

    expected_all = (
        expected_3d + expected_2d
    )

    actual_features = [
        c for c in df.columns
        if c != ID_COLUMN
    ]

    expected_set = set(expected_all)
    actual_set = set(actual_features)





    missing = sorted(
        expected_set - actual_set
    )

    if missing:

        raise ValueError(
            f'\n[{cohort} | padding_{padding}] Features required by training mean/std are missing: {len(missing)} entries.\nExamples:\n{missing[:20]}'
        )





    extra = sorted(
        actual_set - expected_set
    )

    if extra:

        raise ValueError(
            f'\n[{cohort} | padding_{padding}] Extra features not defined by training mean/std: {len(extra)} entries.\nExamples:\n{extra[:20]}'
        )





    if len(actual_features) != len(expected_all):

        raise RuntimeError(
            f'\n[{cohort} | padding_{padding}] Feature count mismatch:\nActual = {len(actual_features)}\nExpected = {len(expected_all)}'
        )

    return {
        "n_2d_features": len(expected_2d),
        "n_3d_features": len(expected_3d),
        "n_total_features": len(expected_all),
    }






def zscore_one_feature(
    values: pd.Series,
    mean_train: float,
    std_train: float,
    feature_name: str,
    cohort: str,
    padding: int,
):


    x = pd.to_numeric(
        values,
        errors="raise",
    ).astype(float)

    array = x.to_numpy(
        dtype=float
    )

    if not np.isfinite(array).all():

        bad_count = int(
            (~np.isfinite(array)).sum()
        )

        raise ValueError(
            f"\n[{cohort} | padding_{padding}] Feature '{feature_name}' contains {bad_count} NaN or Inf values."
        )





    if abs(std_train) > ZERO_STD_TOL:

        z = (
            x - mean_train
        ) / std_train

        return z, False




















    same_as_train_constant = np.allclose(
        array,
        mean_train,
        rtol=0.0,
        atol=ZERO_VALUE_TOL,
    )

    if not same_as_train_constant:
        n_different = int(
            np.sum(
                ~np.isclose(
                    array,
                    mean_train,
                    rtol=0.0,
                    atol=ZERO_VALUE_TOL,
                )
            )
        )

        print(
            f'[ZERO-VAR WARNING] {cohort} | padding_{padding} | {feature_name}: TRAIN mean={mean_train}, std=0; {n_different}/{len(array)} samples differ from the training constant. All are set to Z=0 under the training zero-variance rule.'
        )



    z = pd.Series(
        np.zeros(
            len(x),
            dtype=float,
        ),
        index=x.index,
    )

    return z, True






def process_one_file(
    cohort: str,
    padding: int,
    input_path: Path,
    output_path: Path,
    stats_2d_path: Path,
    stats_3d_path: Path,
):

    print("\n" + "=" * 105)
    print(
        f"{cohort} | padding_{padding}"
    )
    print("=" * 105)

    print(f"[INPUT]  {input_path}")
    print(f"[2D STAT] {stats_2d_path}")
    print(f"[3D STAT] {stats_3d_path}")
    print(f"[OUTPUT] {output_path}")





    stats_2d = load_mean_std(
        path=stats_2d_path,
        padding=padding,
        modality="2D",
        prefix=PREFIX_2D,
    )

    stats_3d = load_mean_std(
        path=stats_3d_path,
        padding=padding,
        modality="3D",
        prefix=PREFIX_3D,
    )





    df = load_merged_table(
        path=input_path,
        cohort=cohort,
        padding=padding,
    )





    feature_info = validate_feature_mapping(
        df=df,
        stats_2d=stats_2d,
        stats_3d=stats_3d,
        cohort=cohort,
        padding=padding,
    )

    print(
        f"[DATA] n={len(df)}, "
        f"3D={feature_info['n_3d_features']}, "
        f"2D={feature_info['n_2d_features']}, "
        f"total={feature_info['n_total_features']}"
    )





    result = df.copy()

    zero_variance_3d = []
    zero_variance_2d = []





    for _, row in stats_3d.iterrows():

        feature = row["merged_feature"]

        mean_train = float(
            row[MEAN_COLUMN]
        )

        std_train = float(
            row[STD_COLUMN]
        )

        transformed, is_zero_variance = (
            zscore_one_feature(
                values=result[feature],
                mean_train=mean_train,
                std_train=std_train,
                feature_name=feature,
                cohort=cohort,
                padding=padding,
            )
        )

        result[feature] = transformed

        if is_zero_variance:
            zero_variance_3d.append(
                feature
            )





    for _, row in stats_2d.iterrows():

        feature = row["merged_feature"]

        mean_train = float(
            row[MEAN_COLUMN]
        )

        std_train = float(
            row[STD_COLUMN]
        )

        transformed, is_zero_variance = (
            zscore_one_feature(
                values=result[feature],
                mean_train=mean_train,
                std_train=std_train,
                feature_name=feature,
                cohort=cohort,
                padding=padding,
            )
        )

        result[feature] = transformed

        if is_zero_variance:
            zero_variance_2d.append(
                feature
            )





    all_feature_columns = [
        c for c in result.columns
        if c != ID_COLUMN
    ]

    numeric_matrix = result[
        all_feature_columns
    ].to_numpy(
        dtype=float
    )

    if not np.isfinite(
        numeric_matrix
    ).all():

        bad_count = int(
            (~np.isfinite(
                numeric_matrix
            )).sum()
        )

        raise RuntimeError(
            f'\n[{cohort} | padding_{padding}] Values remaining after Z-scoring: {bad_count} NaN or Inf values.'
        )


    if not result[
        ID_COLUMN
    ].equals(df[ID_COLUMN]):

        raise RuntimeError(
            f'\n[{cohort} | padding_{padding}] IDs changed after Z-scoring.'
        )


    if list(result.columns) != list(df.columns):

        raise RuntimeError(
            f'\n[{cohort} | padding_{padding}] Column order changed after Z-scoring.'
        )





    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"[ZERO VAR] "
        f"3D={len(zero_variance_3d)}, "
        f"2D={len(zero_variance_2d)}"
    )

    print(
        f"[SUCCESS] samples={result.shape[0]}, "
        f"features={result.shape[1] - 1}, "
        f"columns={result.shape[1]}"
    )

    print(f"[SAVED] {output_path}")

    return {
        "cohort": cohort,
        "padding": padding,
        "input_file": str(input_path),
        "output_file": str(output_path),

        "n_samples": int(
            result.shape[0]
        ),

        "n_3D_features": int(
            feature_info["n_3d_features"]
        ),

        "n_2D_features": int(
            feature_info["n_2d_features"]
        ),

        "n_total_features": int(
            result.shape[1] - 1
        ),

        "n_total_columns": int(
            result.shape[1]
        ),

        "n_zero_variance_3D": int(
            len(zero_variance_3d)
        ),

        "n_zero_variance_2D": int(
            len(zero_variance_2d)
        ),

        "zero_variance_3D_features": ";".join(
            zero_variance_3d
        ),

        "zero_variance_2D_features": ";".join(
            zero_variance_2d
        ),

        "status": "SUCCESS",
    }






def get_train_stat_paths(
    padding: int
):

    stats_2d_path = (
        TRAIN_2D_MEAN_STD_DIR
        / (
            f"mean_std_padding_{padding}_"
            f"2D_radiomics.csv"
        )
    )

    stats_3d_path = (
        TRAIN_3D_MEAN_STD_DIR
        / (
            f"mean_std_padding_{padding}_"
            f"3D_radiomics.csv"
        )
    )

    return (
        stats_2d_path,
        stats_3d_path,
    )






def process_all_cohorts():

    all_results = []

    for cohort_name, base_dir in COHORTS:

        print("\n\n" + "#" * 105)
        print(f"PROCESS DATASET: {cohort_name}")
        print("#" * 105)




        input_dir = (
            base_dir
            / "3D_padding&2D_padding"
            / "2D&3D_padding_radiomics"
        )




        output_dir = (
            base_dir
            / "3D_padding&2D_padding"
            / "Z-score_2D&3D_padding_radiomics"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        cohort_results = []

        for padding in PADDINGS:





            input_path = (
                input_dir
                / (
                    f"{cohort_name}_padding_{padding}_"
                    f"2D_radiomics&3D_radiomics.csv"
                )
            )





            output_path = (
                output_dir
                / (
                    f"{cohort_name}_padding_{padding}_"
                    f"2D_radiomics&3D_radiomics_Z-score.csv"
                )
            )





            (
                stats_2d_path,
                stats_3d_path,
            ) = get_train_stat_paths(
                padding
            )





            result = process_one_file(
                cohort=cohort_name,
                padding=padding,
                input_path=input_path,
                output_path=output_path,
                stats_2d_path=stats_2d_path,
                stats_3d_path=stats_3d_path,
            )

            cohort_results.append(
                result
            )

            all_results.append(
                result
            )





        cohort_audit_path = (
            output_dir
            / (
                f"00_{cohort_name}_"
                f"2D_3D_padding_Zscore_audit.csv"
            )
        )

        pd.DataFrame(
            cohort_results
        ).to_csv(
            cohort_audit_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"\n[AUDIT SAVED] "
            f"{cohort_audit_path}"
        )

    return all_results






def main():

    print("=" * 105)
    print(
        "Apply INTERNAL TRAINING Z-score to "
        "7 merged 2D + 3D peritumoral radiomics datasets"
    )
    print("=" * 105)

    print(
        "\nFormula:"
        "\n"
        "Z = "
        "(X_Evaluation - mean_Train) "
        "/ std_Train_ddof0"
    )

    print(
        "\nWholeROI-Rad peritumoral features:"
        f"\n  {PREFIX_3D}<feature>"
    )

    print(
        "\nMaxROI-Rad peritumoral features:"
        f"\n  {PREFIX_2D}<feature>"
    )

    print(
        f"\nNumber of datasets: {len(COHORTS)}"
    )

    print(
        f"Padding levels: {PADDINGS}"
    )

    results = []

    try:

        results = process_all_cohorts()

    except Exception:

        print(
            "\n"
            + "!" * 105
        )

        print(
            'An error occurred; processing stopped.'
        )

        print(
            'Original input CSVs will not be modified.'
        )

        print(
            'Error details:'
        )

        traceback.print_exc()

        print(
            "!" * 105
        )

        raise





    audit_df = pd.DataFrame(
        results
    )

    overall_audit = (
        ROOT
        / "00_All_7_Datasets_2D_3D_padding_Zscore_audit.csv"
    )

    audit_df.to_csv(
        overall_audit,
        index=False,
        encoding="utf-8-sig",
    )





    expected_files = (
        len(COHORTS)
        * len(PADDINGS)
    )

    print(
        "\n"
        + "=" * 105
    )

    print(
        'Z-scoring completed.'
    )

    print("=" * 105)

    print(
        f'Files processed successfully: {len(results)} / {expected_files}'
    )

    print(
        f'\nNumber of datasets: {len(COHORTS)}'
    )

    print(
        f'Padding settings per dataset: {len(PADDINGS)}'
    )

    print(
        '\nCombined audit file: '
    )

    print(
        overall_audit
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        'All seven evaluation datasets use only mean_train and std_train_ddof0 from the internal training set.'
    )

    print(
        'Means and standard deviations are never recalculated from test, external, or prospective data.'
    )

    print("=" * 105)


if __name__ == "__main__":
    main()