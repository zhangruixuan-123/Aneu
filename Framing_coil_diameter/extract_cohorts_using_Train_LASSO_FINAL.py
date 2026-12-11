import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)




from pathlib import Path
import csv
import hashlib
import math
import os
import sys
import traceback



ID_COLUMN = "ID"
CSV_ENCODING = "utf-8-sig"



PROJECT_ROOT = Path(
    _RESEARCH_ROOT
)

TRAIN_FEATURE_ROOT = (
    PROJECT_ROOT
    / r"diameter\Data\Z-score_p-value_Pearson_LASSO_Data\Interal\Train\Origin\Merge_Final\Singal"
)

AUDIT_ROOT = PROJECT_ROOT / r"diameter\Data_Test"



TRAIN_CLINICAL_LAMBDA_MIN = (
    TRAIN_FEATURE_ROOT
    / "Interal_Train_Origin_clinic_Zscore_p_value_Pearson_LASSO_lambda_min.csv"
)

TRAIN_MAXROI_LAMBDA_MIN = (
    TRAIN_FEATURE_ROOT
    / "Interal_Train_Origin_2D_radiomics_Zscore_p_value_Pearson_LASSO_lambda_min.csv"
)

TRAIN_WHOLEROI_LAMBDA_MIN = (
    TRAIN_FEATURE_ROOT
    / "Interal_Train_Origin_3D_rad_features_Z-score_p_value_Pearson_LASSO_lambda_min.csv"
)

TRAIN_MAXROI_MORP_LAMBDA_1SE = (
    TRAIN_FEATURE_ROOT
    / "Interal_Train_Origin_2D_computer_value_Zscore_p_value_Pearson_LASSO_lambda_1se.csv"
)



FEATURE_TASKS = [
    {
        "dataset": "Clinical",
        "source_key": "clinic",
        "lambda": "lambda_min",
        "train": TRAIN_CLINICAL_LAMBDA_MIN,
    },
    {
        "dataset": "MaxROI-Rad",
        "source_key": "MaxROI-Rad",
        "lambda": "lambda_min",
        "train": TRAIN_MAXROI_LAMBDA_MIN,
    },
    {
        "dataset": "WholeROI-Rad",
        "source_key": "WholeROI-Rad",
        "lambda": "lambda_min",
        "train": TRAIN_WHOLEROI_LAMBDA_MIN,
    },
    {
        "dataset": "MaxROI-Morp",
        "source_key": "MaxROI-Morp",
        "lambda": "lambda_1se",
        "train": TRAIN_MAXROI_MORP_LAMBDA_1SE,
    },
]



COHORTS = [
    {
        "name": "Interal_Test_Origin",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\Interal\\Test\\Origin\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\Interal_Test\Origin",
        "sources": {
            "clinic": "Interal_Test_Origin_clinic_Z-score.csv",
            "MaxROI-Rad": "Interal_Test_Origin_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "Interal_Test_Origin_3D_rad_features_Z-score.csv",
            "MaxROI-Morp": "Interal_Test_Origin_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "Interal_Test_Origin_clinic",
            "MaxROI-Rad": "Interal_Test_Origin_2D_radiomics",
            "WholeROI-Rad": "Interal_Test_Origin_3D_rad_features",
            "MaxROI-Morp": "Interal_Test_Origin_2D_computer_value",
        },
    },
    {
        "name": "Interal_Test_Pre",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\Interal\\Test\\Pre\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\Interal_Test\Pre",
        "sources": {
            "clinic": "Interal_Test_clinic_Z-score.csv",
            "MaxROI-Rad": "Interal_Test_Pre_2D_radiomics_Final_zscore.csv",
            "WholeROI-Rad": "Interal_Test_Pre_3D_radiomics_Final_zscore.csv",
            "MaxROI-Morp": "Interal_Test_Pre_2D_computer_value_Final_zscore.csv",
        },
        "output_stems": {
            "clinic": "Interal_Test_clinic",
            "MaxROI-Rad": "Interal_Test_Pre_2D_radiomics_Final",
            "WholeROI-Rad": "Interal_Test_Pre_3D_radiomics_Final",
            "MaxROI-Morp": "Interal_Test_Pre_2D_computer_value_Final",
        },
    },
    {
        "name": "Qianzhan_Interal_Pre",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\Qianzhan\\Interal_Pre\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\Prospective\Interal_Pre",
        "sources": {
            "clinic": "Qianzhan_Interal_Clinic_Z-score.csv",
            "MaxROI-Rad": "Qianzhan_Interal_Pre_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "Qianzhan_Interal_Pre_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "Qianzhan_Interal_Pre_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "Qianzhan_Interal_Clinic",
            "MaxROI-Rad": "Qianzhan_Interal_Pre_2D_radiomics",
            "WholeROI-Rad": "Qianzhan_Interal_Pre_3D_radiomics",
            "MaxROI-Morp": "Qianzhan_Interal_Pre_2D_computer_value",
        },
    },
    {
        "name": "Qianzhan_Santai_Pre",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\Qianzhan\\Santai_Pre\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\Prospective\Santai_Pre",
        "sources": {
            "clinic": "Qianzhan_Santai_Clinic_Z-score.csv",
            "MaxROI-Rad": "Qianzhan_Santai_Pre_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "Qianzhan_Santai_Pre_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "Qianzhan_Santai_Pre_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "Qianzhan_Santai_Clinic",
            "MaxROI-Rad": "Qianzhan_Santai_Pre_2D_radiomics",
            "WholeROI-Rad": "Qianzhan_Santai_Pre_3D_radiomics",
            "MaxROI-Morp": "Qianzhan_Santai_Pre_2D_computer_value",
        },
    },
    {
        "name": "WaibuTest_Santai_Origin",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\WaibuTest\\Santai\\Origin\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\ExternalTest_Santai\Origin",
        "sources": {
            "clinic": "WaibuTest_Santai_Clinic_Z-score.csv",
            "MaxROI-Rad": "WaibuTest_Santai_Origin_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "WaibuTest_Santai_Origin_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "WaibuTest_Santai_Origin_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "WaibuTest_Santai_Clinic",
            "MaxROI-Rad": "WaibuTest_Santai_Origin_2D_radiomics",
            "WholeROI-Rad": "WaibuTest_Santai_Origin_3D_radiomics",
            "MaxROI-Morp": "WaibuTest_Santai_Origin_2D_computer_value",
        },
    },
    {
        "name": "WaibuTest_Santai_Pre",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\WaibuTest\\Santai\\Pre\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\ExternalTest_Santai\Pre",
        "sources": {
            "clinic": "WaibuTest_Santai_Clinic_Z-score.csv",
            "MaxROI-Rad": "WaibuTest_Santai_Pre_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "WaibuTest_Santai_Pre_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "WaibuTest_Santai_Pre_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "WaibuTest_Santai_Clinic",
            "MaxROI-Rad": "WaibuTest_Santai_Pre_2D_radiomics",
            "WholeROI-Rad": "WaibuTest_Santai_Pre_3D_radiomics",
            "MaxROI-Morp": "WaibuTest_Santai_Pre_2D_computer_value",
        },
    },
    {
        "name": "WaibuTest_Siyuan_Origin",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\WaibuTest\\Siyuan\\Origin\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\ExternalTest_Siyuan\Origin",
        "sources": {
            "clinic": "WaibuTest_Siyuan_Clinic_Z-score.csv",
            "MaxROI-Rad": "WaibuTest_Siyuan_Origin_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "WaibuTest_Siyuan_Origin_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "WaibuTest_Siyuan_Origin_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "WaibuTest_Siyuan_Clinic",
            "MaxROI-Rad": "WaibuTest_Siyuan_Origin_2D_radiomics",
            "WholeROI-Rad": "WaibuTest_Siyuan_Origin_3D_radiomics",
            "MaxROI-Morp": "WaibuTest_Siyuan_Origin_2D_computer_value",
        },
    },
    {
        "name": "WaibuTest_Siyuan_Pre",
        "input_root": PROJECT_ROOT / 'Data\\\u6570\u636e\u6c47\u603b\\WaibuTest\\Siyuan\\Pre\\Z-score',
        "output_root": PROJECT_ROOT / r"diameter\Data_Test\ExternalTest_Siyuan\Pre",
        "sources": {
            "clinic": "WaibuTest_Siyuan_Clinic_Z-score.csv",
            "MaxROI-Rad": "WaibuTest_Siyuan_Pre_2D_radiomics_Z-score.csv",
            "WholeROI-Rad": "WaibuTest_Siyuan_Pre_3D_radiomics_Z-score.csv",
            "MaxROI-Morp": "WaibuTest_Siyuan_Pre_2D_computer_value_Z-score.csv",
        },
        "output_stems": {
            "clinic": "WaibuTest_Siyuan_Clinic",
            "MaxROI-Rad": "WaibuTest_Siyuan_Pre_2D_radiomics",
            "WholeROI-Rad": "WaibuTest_Siyuan_Pre_3D_radiomics",
            "MaxROI-Morp": "WaibuTest_Siyuan_Pre_2D_computer_value",
        },
    },
]



def fail(message):
    raise RuntimeError(str(message))


def normalize_id(value):
    
    s = str(value).strip()
    lower = s.lower()

    if lower.endswith(".nii.gz"):
        s = s[:-7]
    elif lower.endswith(".nii"):
        s = s[:-4]

    return s.strip()


def ensure_file_exists(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(
            f'{description} does not exist:\n{path}'
        )

    if not path.is_file():
        raise FileNotFoundError(
            f'{description} is not a file:\n{path}'
        )


def sha256_file(path: Path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def check_unique_header(header, description, path):
    if not header:
        fail(
            f'{description}No header found:\n{path}'
        )

    if header[0] != ID_COLUMN:
        fail(
            f"{description}The first column must be '{ID_COLUMN}'; found '{header[0]}'：\n{path}"
        )

    if any(
        str(col).strip() == ""
        for col in header
    ):
        fail(
            f'{description}Empty column names found:\n{path}'
        )

    seen = set()
    duplicates = []

    for col in header:
        if col in seen:
            duplicates.append(col)
        else:
            seen.add(col)

    if duplicates:
        fail(
            f'{description}Duplicate column names found: {sorted(set(duplicates))[:30]}\n{path}'
        )


def read_header(path: Path, description: str):
    ensure_file_exists(
        path,
        description,
    )

    with path.open(
        "r",
        encoding=CSV_ENCODING,
        newline="",
    ) as f:

        reader = csv.reader(f)

        try:
            header = next(reader)
        except StopIteration:
            fail(
                f'{description} is an empty file:\n{path}'
            )

    check_unique_header(
        header,
        description,
        path,
    )

    return header


def get_train_selected_features(
    train_path: Path,
    dataset_name: str,
    lambda_name: str,
):
    

    description = (
        f"TRAIN selected table "
        f"[{dataset_name} | {lambda_name}]"
    )

    header = read_header(
        train_path,
        description,
    )

    selected_features = (
        header[1:]
    )

    if not selected_features:
        fail(
            f'{description} has no features after the first column:\n{train_path}'
        )

    return selected_features


def build_output_filename(
    lambda_name: str,
    output_stem: str,
):
    

    if lambda_name == "lambda_min":
        suffix = (
            "_Zscore_p_value_Pearson_"
            "LASSO_lambda_min.csv"
        )

    elif lambda_name == "lambda_1se":
        suffix = (
            "_Zscore_p_value_Pearson_"
            "LASSO_lambda_1se.csv"
        )

    else:
        fail(
            f'Unknown lambda: {lambda_name}'
        )

    return output_stem + suffix



def extract_source_exact(
    source_path: Path,
    output_path: Path,
    selected_features,
    description: str,
):

    source_header = read_header(
        source_path,
        description,
    )

    source_index = {
        name: idx
        for idx, name in enumerate(
            source_header
        )
    }

    missing_features = [
        feature
        for feature in selected_features
        if feature not in source_index
    ]

    if missing_features:
        fail(
            f'{description} is missing the final features selected on the training set: {len(missing_features)} entries\n'
            + "\n".join(
                f"  - {x}"
                for x in missing_features[:30]
            )
            + f"\nSOURCE: {source_path}"
        )

    selected_indices = [
        source_index[
            feature
        ]
        for feature in selected_features
    ]

    expected_output_header = (
        [ID_COLUMN]
        + list(selected_features)
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    seen_ids = set()
    row_count = 0

    try:

        with source_path.open(
            "r",
            encoding=CSV_ENCODING,
            newline="",
        ) as source_file, temp_path.open(
            "w",
            encoding=CSV_ENCODING,
            newline="",
        ) as output_file:

            reader = csv.reader(
                source_file
            )

            writer = csv.writer(
                output_file,
                lineterminator="\n",
            )

            header = next(
                reader
            )

            writer.writerow(
                expected_output_header
            )

            expected_source_columns = (
                len(header)
            )

            for line_number, row in enumerate(
                reader,
                start=2,
            ):

                if len(row) != expected_source_columns:
                    fail(
                        f'{description} row {line_number} has an unexpected field count: {len(row)} != {expected_source_columns}\n{source_path}'
                    )

                raw_id = row[0]

                normalized_id = normalize_id(
                    raw_id
                )

                if normalized_id == "":
                    fail(
                        f'{description} row {line_number} has an empty ID.'
                    )

                if normalized_id in seen_ids:
                    fail(
                        f'{description} contains duplicate IDs: {normalized_id}'
                    )

                seen_ids.add(
                    normalized_id
                )

                selected_values = [
                    row[idx]
                    for idx in selected_indices
                ]

                for feature, raw_value in zip(
                    selected_features,
                    selected_values,
                ):

                    text = (
                        str(raw_value)
                        .strip()
                    )

                    if text == "":
                        fail(
                            f"{description} with ID={raw_id}, feature '{feature}' is empty."
                        )

                    try:
                        value = float(
                            text
                        )
                    except Exception:
                        fail(
                            f"{description} with ID={raw_id}, feature '{feature}' is not numeric: {raw_value!r}"
                        )

                    if not math.isfinite(
                        value
                    ):
                        fail(
                            f"{description} with ID={raw_id}, feature '{feature}' is NaN or Inf: {raw_value!r}"
                        )

                writer.writerow(
                    [raw_id]
                    + selected_values
                )

                row_count += 1

        if row_count == 0:
            fail(
                f'{description} contains no data rows:\n{source_path}'
            )

        os.replace(
            temp_path,
            output_path,
        )

    finally:

        if temp_path.exists():
            temp_path.unlink()

    return {
        "rows": row_count,
        "output_header": expected_output_header,
        "selected_indices": selected_indices,
    }



def verify_output_exact(
    source_path: Path,
    output_path: Path,
    selected_features,
    selected_indices,
    description: str,
):
    

    with source_path.open(
        "r",
        encoding=CSV_ENCODING,
        newline="",
    ) as source_file, output_path.open(
        "r",
        encoding=CSV_ENCODING,
        newline="",
    ) as output_file:

        source_reader = csv.reader(
            source_file
        )

        output_reader = csv.reader(
            output_file
        )

        source_header = next(
            source_reader
        )

        output_header = next(
            output_reader
        )

        expected_header = (
            [ID_COLUMN]
            + list(selected_features)
        )

        if output_header != expected_header:
            fail(
                f'{description} the saved header differs from the source.'
            )

        verified_rows = 0

        while True:

            try:
                source_row = next(
                    source_reader
                )
                source_end = False

            except StopIteration:
                source_row = None
                source_end = True

            try:
                output_row = next(
                    output_reader
                )
                output_end = False

            except StopIteration:
                output_row = None
                output_end = True

            if (
                source_end
                and output_end
            ):
                break

            if (
                source_end
                != output_end
            ):
                fail(
                    f'{description} the saved row count differs from the source.'
                )

            expected_row = (
                [source_row[0]]
                + [
                    source_row[idx]
                    for idx in selected_indices
                ]
            )

            if output_row != expected_row:

                row_number = (
                    verified_rows
                    + 2
                )

                mismatch_index = None

                for j, (
                    actual,
                    expected,
                ) in enumerate(
                    zip(
                        output_row,
                        expected_row,
                    )
                ):

                    if actual != expected:
                        mismatch_index = j
                        break

                if mismatch_index is None:
                    mismatch_index = min(
                        len(output_row),
                        len(expected_row),
                    )

                if mismatch_index == 0:
                    field_name = ID_COLUMN
                elif (
                    mismatch_index
                    <= len(selected_features)
                ):
                    field_name = selected_features[
                        mismatch_index - 1
                    ]
                else:
                    field_name = "<row_length>"

                fail(
                    f"{description} after saving, row {row_number} field '{field_name}' does not exactly match the source file."
                )

            verified_rows += 1

    return verified_rows



def validate_configuration():
    if len(FEATURE_TASKS) != 4:
        fail(
            f'Incorrect FEATURE_TASKS count: {len(FEATURE_TASKS)} != 4'
        )

    expected_task_pairs = {
        ("Clinical", "lambda_min"),
        ("MaxROI-Rad", "lambda_min"),
        ("WholeROI-Rad", "lambda_min"),
        ("MaxROI-Morp", "lambda_1se"),
    }

    actual_task_pairs = {
        (task["dataset"], task["lambda"])
        for task in FEATURE_TASKS
    }

    if actual_task_pairs != expected_task_pairs:
        fail(
            f'FEATURE_TASKS differs from the fixed rules.\nActual={sorted(actual_task_pairs)}\nExpected={sorted(expected_task_pairs)}'
        )

    source_keys = [
        task["source_key"]
        for task in FEATURE_TASKS
    ]

    if len(source_keys) != len(set(source_keys)):
        fail(
            f'Duplicate FEATURE_TASKS source_key: {source_keys}'
        )

    if len(COHORTS) != 8:
        fail(
            f'Incorrect COHORTS count: {len(COHORTS)} != 8'
        )

    cohort_names = [
        cohort["name"]
        for cohort in COHORTS
    ]

    if len(cohort_names) != len(set(cohort_names)):
        fail(
            f'Duplicate COHORTS names: {cohort_names}'
        )

    for cohort in COHORTS:
        missing_source_keys = [
            key
            for key in source_keys
            if key not in cohort["sources"]
        ]

        missing_stem_keys = [
            key
            for key in source_keys
            if key not in cohort["output_stems"]
        ]

        if missing_source_keys or missing_stem_keys:
            fail(
                f"Cohort {cohort['name']} incomplete configuration.\nMissing sources={missing_source_keys}\nmissing output_stems={missing_stem_keys}"
            )

        output_root = cohort["output_root"]
        output_root_text = str(output_root).lower()

        forbidden_folder_tokens = (
            "\\lambda_min",
            "\\lambda_1se",
            "\\λmin",
            "\\λ1se",
            "\\λ_min",
            "\\λ_1se",
        )

        if any(token in output_root_text for token in forbidden_folder_tokens):
            fail(
                f'The output root must not include a lambda subdirectory:\n{output_root}'
            )



def preflight_check():

    print(
        "\n"
        + "=" * 120
    )

    print(
        "PREFLIGHT: checking all ACTUAL input files"
    )

    print(
        "=" * 120
    )

    records = []
    unique_paths = {}

    for task in FEATURE_TASKS:

        train_path = task[
            "train"
        ]

        unique_paths.setdefault(
            str(train_path),
            {
                "type": "TRAIN selected",
                "path": train_path,
                "used_by": [],
            },
        )

        unique_paths[
            str(train_path)
        ][
            "used_by"
        ].append(
            (
                f"{task['dataset']}|"
                f"{task['lambda']}"
            )
        )

    for cohort in COHORTS:
        for task in FEATURE_TASKS:
            source_key = task[
                "source_key"
            ]

            source_path = (
                cohort["input_root"]
                / cohort["sources"][source_key]
            )

            unique_paths.setdefault(
                str(source_path),
                {
                    "type": "TARGET source",
                    "path": source_path,
                    "used_by": [],
                },
            )

            unique_paths[
                str(source_path)
            ][
                "used_by"
            ].append(
                (
                    f"{cohort['name']}|"
                    f"{task['dataset']}"
                )
            )

    for item in unique_paths.values():

        path = item[
            "path"
        ]

        exists = bool(
            path.exists()
            and path.is_file()
        )

        row = {
            "type": item["type"],
            "path": str(path),
            "used_by": ";".join(
                sorted(
                    set(
                        item["used_by"]
                    )
                )
            ),
            "exists": exists,
        }

        records.append(
            row
        )

        print(
            f"[{'OK' if exists else 'MISSING':7}] "
            f"{item['type']:<15} | "
            f"{row['used_by']:<60} | "
            f"{path}"
        )

    missing = [
        r
        for r in records
        if not r["exists"]
    ]

    if missing:

        print(
            '\n[ERROR] The following configuration files are missing:'
        )

        for row in missing:

            print(
                f"  - {row['type']} | "
                f"{row['used_by']}\n"
                f"    {row['path']}"
            )

        fail(
            f' contains {len(missing)} required input files are missing. Feature extraction has not started.'
        )

    print(
        f'\n[PATH CHECK PASS] {len(records)}/{len(records)} required input files are present.'
    )

    return records



def process_one_task(
    cohort: dict,
    task: dict,
):

    cohort_name = cohort[
        "name"
    ]

    dataset_name = task[
        "dataset"
    ]

    lambda_name = task[
        "lambda"
    ]

    train_path = task[
        "train"
    ]

    source_key = task[
        "source_key"
    ]

    source_path = (
        cohort["input_root"]
        / cohort["sources"][source_key]
    )

    output_dir = cohort[
        "output_root"
    ]

    output_stem = cohort[
        "output_stems"
    ][
        source_key
    ]

    output_filename = (
        build_output_filename(
            lambda_name=lambda_name,
            output_stem=output_stem,
        )
    )

    output_path = (
        output_dir
        / output_filename
    )

    print(
        "\n"
        + "=" * 120
    )

    print(
        f"{cohort_name} | "
        f"{dataset_name} | "
        f"{lambda_name}"
    )

    print(
        "=" * 120
    )

    print(
        f"[TRAIN ] {train_path}"
    )

    print(
        f"[SOURCE] {source_path}"
    )

    print(
        f"[OUTPUT] {output_path}"
    )


    selected_features = (
        get_train_selected_features(
            train_path=train_path,
            dataset_name=dataset_name,
            lambda_name=lambda_name,
        )
    )

    print(
        f"[FEATURES] "
        f"{len(selected_features)} selected"
    )


    extraction = (
        extract_source_exact(
            source_path=source_path,
            output_path=output_path,
            selected_features=selected_features,
            description=(
                f"TARGET source "
                f"[{cohort_name} | {dataset_name} | {lambda_name}]"
            ),
        )
    )


    verified_rows = (
        verify_output_exact(
            source_path=source_path,
            output_path=output_path,
            selected_features=selected_features,
            selected_indices=extraction[
                "selected_indices"
            ],
            description=(
                f"TARGET output "
                f"[{cohort_name} | {dataset_name} | {lambda_name}]"
            ),
        )
    )

    if verified_rows != extraction[
        "rows"
    ]:

        fail(
            f"{cohort_name} | {dataset_name} | {lambda_name} unexpected number of validation rows: {verified_rows} != {extraction['rows']}"
        )

    print(
        f"[EXACT VERIFY PASS] "
        f"{verified_rows} rows; "
        f"all IDs and selected feature cells "
        f"match source CSV exactly."
    )

    print(
        f"[SUCCESS] "
        f"samples={verified_rows}, "
        f"selected_features={len(selected_features)}, "
        f"columns={len(selected_features) + 1}"
    )

    print(
        f"[SAVED] {output_path}"
    )

    return {
        "cohort": cohort_name,
        "dataset": dataset_name,
        "lambda": lambda_name,
        "train_selected_file": str(train_path),
        "source_file": str(source_path),
        "output_file": str(output_path),
        "n_source_samples": verified_rows,
        "n_selected_features": len(selected_features),
        "n_output_columns": len(selected_features) + 1,
        "first_selected_feature": selected_features[0],
        "last_selected_feature": selected_features[-1],
        "output_sha256": sha256_file(
            output_path
        ),
        "status": "SUCCESS",
    }



AUDIT_FIELDS = [
    "cohort",
    "dataset",
    "lambda",
    "train_selected_file",
    "source_file",
    "output_file",
    "n_source_samples",
    "n_selected_features",
    "n_output_columns",
    "first_selected_feature",
    "last_selected_feature",
    "output_sha256",
    "status",
]


def save_dict_rows_csv(
    path: Path,
    rows,
    fieldnames,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding=CSV_ENCODING,
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                row
            )



def main():

    print(
        "=" * 120
    )

    print(
        "Extract Test / External / Prospective features using "
        "Internal Train final LASSO feature names"
    )

    print(
        "=" * 120
    )

    validate_configuration()

    lambda_min_count = sum(
        task["lambda"]
        == "lambda_min"
        for task in FEATURE_TASKS
    )

    lambda_1se_count = sum(
        task["lambda"]
        == "lambda_1se"
        for task in FEATURE_TASKS
    )

    if (
        lambda_min_count != 3
        or lambda_1se_count != 1
        or len(FEATURE_TASKS) != 4
    ):
        fail(
            f'Invalid FEATURE_TASKS configuration: lambda_min={lambda_min_count}, lambda_1se={lambda_1se_count}, total={len(FEATURE_TASKS)}; expected 3 / 1 / 4.'
        )

    print(
        "\nConfigured feature tasks per cohort:"
    )

    print(
        f"  lambda_min : "
        f"{lambda_min_count}"
    )

    print(
        f"  lambda_1se : "
        f"{lambda_1se_count}"
    )

    print(
        f"  total      : "
        f"{len(FEATURE_TASKS)}"
    )

    print(
        "\nFixed rules:"
    )

    print(
        "  Clinical     : lambda_min"
    )

    print(
        "  MaxROI-Rad   : lambda_min"
    )

    print(
        "  WholeROI-Rad : lambda_min"
    )

    print(
        "  MaxROI-Morp  : lambda_1se"
    )

    expected_total = (
        len(COHORTS)
        * len(FEATURE_TASKS)
    )

    print(
        "\nExpected outputs:"
    )

    print(
        f"  cohorts     : {len(COHORTS)}"
    )

    print(
        f"  per cohort  : {len(FEATURE_TASKS)} files"
    )

    print(
        f"  total       : {expected_total} files"
    )

    print(
        "\nOutput rule: DIRECTLY into each configured output_root; "
        "no lambda subfolders."
    )


    for cohort in COHORTS:
        cohort["output_root"].mkdir(
            parents=True,
            exist_ok=True,
        )

    AUDIT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )


    path_records = (
        preflight_check()
    )

    path_check_path = (
        AUDIT_ROOT
        / "00_feature_extraction_path_check.csv"
    )

    save_dict_rows_csv(
        path=path_check_path,
        rows=path_records,
        fieldnames=[
            "type",
            "used_by",
            "path",
            "exists",
        ],
    )

    results = []

    try:


        for cohort_index, cohort in enumerate(
            COHORTS,
            start=1,
        ):

            print(
                "\n\n"
                + "#" * 120
            )

            print(
                f"PROCESS COHORT {cohort_index}/{len(COHORTS)}: "
                f"{cohort['name']}"
            )

            print(
                f"INPUT ROOT : {cohort['input_root']}"
            )

            print(
                f"OUTPUT ROOT: {cohort['output_root']}"
            )

            print(
                "#" * 120
            )

            for task_index, task in enumerate(
                FEATURE_TASKS,
                start=1,
            ):

                print(
                    f"\n[{cohort['name']} TASK "
                    f"{task_index}/{len(FEATURE_TASKS)}]"
                )

                result = (
                    process_one_task(
                        cohort=cohort,
                        task=task,
                    )
                )

                results.append(
                    result
                )

    except Exception:

        print(
            "\n"
            + "!" * 120
        )

        print(
            'An error occurred; processing stopped.'
        )

        print(
            'Original training, test, external, and prospective files will not be modified.'
        )

        print(
            'See the traceback below.'
        )

        traceback.print_exc()

        print(
            "!" * 120
        )

        raise


    cohort_audit_paths = []

    for cohort in COHORTS:
        cohort_name = cohort[
            "name"
        ]

        cohort_results = [
            row
            for row in results
            if row["cohort"]
            == cohort_name
        ]

        if len(cohort_results) != len(FEATURE_TASKS):
            fail(
                f'{cohort_name} incorrect number of output tasks: {len(cohort_results)} != {len(FEATURE_TASKS)}'
            )

        cohort_audit_path = (
            cohort["output_root"]
            / f"00_{cohort_name}_feature_extraction_audit.csv"
        )

        save_dict_rows_csv(
            path=cohort_audit_path,
            rows=cohort_results,
            fieldnames=AUDIT_FIELDS,
        )

        cohort_audit_paths.append(
            cohort_audit_path
        )

    global_audit_path = (
        AUDIT_ROOT
        / "00_all_8_cohorts_feature_extraction_using_Train_LASSO_audit.csv"
    )

    save_dict_rows_csv(
        path=global_audit_path,
        rows=results,
        fieldnames=AUDIT_FIELDS,
    )


    if len(results) != expected_total:
        fail(
            f'Incorrect total number of output tasks: {len(results)} != {expected_total}'
        )

    for row in results:
        if row["dataset"] in {
            "Clinical",
            "MaxROI-Rad",
            "WholeROI-Rad",
        }:
            if row["lambda"] != "lambda_min":
                fail(
                    f"Unexpected lambda: {row['cohort']} | {row['dataset']} | {row['lambda']}"
                )

        elif row["dataset"] == "MaxROI-Morp":
            if row["lambda"] != "lambda_1se":
                fail(
                    f"Unexpected lambda: {row['cohort']} | {row['dataset']} | {row['lambda']}"
                )

        else:
            fail(
                f"Unconfigured dataset: {row['dataset']}"
            )


    print(
        "\n"
        + "=" * 120
    )

    print(
        "ALL FEATURE EXTRACTIONS COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 120
    )

    print(
        f"Cohorts processed : {len(COHORTS)}"
    )

    print(
        f"Files per cohort  : {len(FEATURE_TASKS)}"
    )

    print(
        f"Grand total       : {len(results)}"
    )

    print(
        "\nCohort output roots and audits:"
    )

    for cohort, audit_path in zip(
        COHORTS,
        cohort_audit_paths,
    ):
        print(
            f"  {cohort['name']}:"
        )
        print(
            f"    output = {cohort['output_root']}"
        )
        print(
            f"    audit  = {audit_path}"
        )

    print(
        "\nGlobal audit:"
    )

    print(
        global_audit_path
    )

    print(
        "\nPath check:"
    )

    print(
        path_check_path
    )

    print(
        "=" * 120
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"\n[FATAL] {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
