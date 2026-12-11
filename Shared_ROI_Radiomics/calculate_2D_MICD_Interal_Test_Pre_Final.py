




from __future__ import annotations

import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)


import csv
import logging
import math
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    label as connected_component_label,
)






BASE_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT')
)

DATA_ROOT = BASE_DIR / "2D_CUT"

GLOBAL_LOG_PATH = (
    DATA_ROOT / "Interal/Test/Pre/"
    "calculate_2D_MICD_Interal_Test_Pre_Final.log"
)

GLOBAL_SUMMARY_PATH = (
    DATA_ROOT / "Interal/Test/Pre/"
    "calculate_2D_MICD_Interal_Test_Pre_Final_summary.csv"
)

RESULT_COLUMNS: Tuple[str, ...] = (
    "ID",
    "Maximum_Inscribed_Circle_Diameter",
)


BINARIZE_ALL_POSITIVE_LABELS = True
TARGET_LABEL = 1



KEEP_LARGEST_CONNECTED_COMPONENT = True



FILL_INTERNAL_HOLES = True


CONNECTED_COMPONENT_STRUCTURE = np.ones((3, 3), dtype=np.uint8)


VERIFY_IMAGE_LABEL_SIZE = True


OVERWRITE_OUTPUT = True


CHECKPOINT_EVERY = 10


MAX_CASES_PER_DATASET: Optional[int] = None


OUTPUT_DECIMALS = 8






@dataclass(frozen=True)
class DatasetConfig:
    name: str
    image_dir: Path
    label_dir: Path
    output_csv: Path

    @property
    def failed_csv(self) -> Path:
        return self.output_csv.with_name(
            self.output_csv.stem + "_failed_cases.csv"
        )































































































DATASETS: Tuple[DatasetConfig, ...] = (
    DatasetConfig(
        name="Interal_Test_Pre",
        image_dir=DATA_ROOT / "Interal/Test/Pre/2D_images",
        label_dir=DATA_ROOT / "Interal/Test/Pre/2D_labels",
        output_csv=(
            DATA_ROOT
            / "Interal/Test/Pre/"
              "Interal_Test_Pre_2D_MICD_Final.csv"
        ),
    ),
)





def configure_logging() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(
        GLOBAL_LOG_PATH,
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)






def is_nifti_file(path: Path) -> bool:
    lower_name = path.name.lower()
    return path.is_file() and (
        lower_name.endswith(".nii.gz")
        or lower_name.endswith(".nii")
    )


def natural_sort_key(text: str) -> List[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]


def build_exact_filename_index(
    directory: Path,
) -> Dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f'Directory does not exist: {directory}')

    index: Dict[str, Path] = {}

    for path in sorted(
        directory.iterdir(),
        key=lambda item: natural_sort_key(item.name),
    ):
        if not is_nifti_file(path):
            continue

        if path.name in index:
            raise RuntimeError(
                f'Duplicate filename found: {path.name}'
            )

        index[path.name] = path

    if not index:
        raise RuntimeError(
            f'No .nii or .nii.gz files found in the directory: {directory}'
        )

    return index






def squeeze_single_slice_array(
    array: np.ndarray,
    source_name: str,
) -> np.ndarray:

    if array.ndim == 2:
        return array

    if array.ndim != 3:
        raise ValueError(
            f'{source_name}Invalid dimensionality: shape={array.shape}'
        )

    singleton_axes = [
        axis
        for axis, size in enumerate(array.shape)
        if int(size) == 1
    ]

    if len(singleton_axes) != 1:
        raise ValueError(
            f'{source_name}Not a single-slice 2D NIfTI: shape={array.shape}, singleton_axes={singleton_axes}'
        )

    return np.squeeze(
        array,
        axis=singleton_axes[0],
    )


def keep_largest_component(
    mask_2d: np.ndarray,
) -> Tuple[np.ndarray, int, int]:

    labeled_array, component_count = connected_component_label(
        mask_2d,
        structure=CONNECTED_COMPONENT_STRUCTURE,
    )

    if component_count == 0:
        raise ValueError('Label is empty; no ROI foreground was found.')

    if component_count == 1:
        return mask_2d.astype(bool), 1, 0

    component_sizes = np.bincount(
        labeled_array.ravel()
    )
    component_sizes[0] = 0

    largest_component_label = int(
        np.argmax(component_sizes)
    )

    largest_mask = (
        labeled_array == largest_component_label
    )

    removed_pixels = int(
        np.count_nonzero(mask_2d)
        - np.count_nonzero(largest_mask)
    )

    return (
        largest_mask.astype(bool),
        int(component_count),
        removed_pixels,
    )


def read_case_mask(
    image_path: Path,
    label_path: Path,
) -> Tuple[np.ndarray, Dict[str, object]]:
    label_image = sitk.ReadImage(str(label_path))
    label_array = sitk.GetArrayFromImage(label_image)
    label_2d_raw = squeeze_single_slice_array(
        label_array,
        source_name=f"label {label_path.name}",
    )

    if not np.all(np.isfinite(label_2d_raw)):
        raise ValueError('Label contains NaN or Inf.')

    if BINARIZE_ALL_POSITIVE_LABELS:
        mask_2d = label_2d_raw > 0
    else:
        mask_2d = (
            np.rint(label_2d_raw).astype(np.int64)
            == TARGET_LABEL
        )

    if not np.any(mask_2d):
        raise ValueError('Label is empty; no ROI foreground was found.')

    original_foreground_pixels = int(
        np.count_nonzero(mask_2d)
    )

    component_count = 1
    removed_component_pixels = 0

    if KEEP_LARGEST_CONNECTED_COMPONENT:
        (
            mask_2d,
            component_count,
            removed_component_pixels,
        ) = keep_largest_component(mask_2d)

    if FILL_INTERNAL_HOLES:
        mask_2d = binary_fill_holes(mask_2d)

    mask_2d = np.asarray(
        mask_2d,
        dtype=bool,
    )

    final_foreground_pixels = int(
        np.count_nonzero(mask_2d)
    )

    if final_foreground_pixels == 0:
        raise ValueError('ROI is empty after mask preprocessing.')

    if VERIFY_IMAGE_LABEL_SIZE:
        image = sitk.ReadImage(str(image_path))
        image_array = sitk.GetArrayFromImage(image)
        image_2d = squeeze_single_slice_array(
            image_array,
            source_name=f"image {image_path.name}",
        )

        if image_2d.shape != mask_2d.shape:
            raise ValueError(
                f'Image and label 2D shapes differ: image={image_2d.shape}, label={mask_2d.shape}'
            )

    metadata: Dict[str, object] = {
        "original_foreground_pixels": (
            original_foreground_pixels
        ),
        "final_foreground_pixels": (
            final_foreground_pixels
        ),
        "component_count": component_count,
        "removed_component_pixels": (
            removed_component_pixels
        ),
        "mask_height": int(mask_2d.shape[0]),
        "mask_width": int(mask_2d.shape[1]),
    }

    return mask_2d, metadata






def maximum_inscribed_circle_diameter(
    mask_2d: np.ndarray,
) -> float:

    distance_map = distance_transform_edt(
        mask_2d,
        sampling=(1.0, 1.0),
    )

    maximum_radius = float(
        np.max(distance_map)
    )

    return float(2.0 * maximum_radius)


def calculate_micd(mask_2d: np.ndarray) -> float:
    value = maximum_inscribed_circle_diameter(mask_2d)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid MICD: {value}")
    return value






def save_dataframe_atomic(
    dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(
            f'Output file already exists: {output_path}'
        )

    temporary_path = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )

    try:
        dataframe.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8-sig",
            float_format=(
                f"%.{OUTPUT_DECIMALS}f"
            ),
        )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_failed_cases(
    failed_rows: Sequence[Mapping[str, object]],
    failed_csv: Path,
) -> None:
    columns = (
        "dataset",
        "ID",
        "image_path",
        "label_path",
        "error_type",
        "error",
        "traceback",
    )

    failed_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with failed_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()

        for row in failed_rows:
            writer.writerow(row)






def process_dataset(
    dataset: DatasetConfig,
) -> Dict[str, object]:
    logging.info("=" * 105)
    logging.info('Dataset: %s', dataset.name)
    logging.info('Image directory: %s', dataset.image_dir)
    logging.info('Label directory: %s', dataset.label_dir)
    logging.info('Output CSV: %s', dataset.output_csv)

    image_index = build_exact_filename_index(
        dataset.image_dir
    )
    label_index = build_exact_filename_index(
        dataset.label_dir
    )

    matched_filenames = sorted(
        set(image_index) & set(label_index),
        key=natural_sort_key,
    )

    images_without_labels = sorted(
        set(image_index) - set(label_index),
        key=natural_sort_key,
    )

    labels_without_images = sorted(
        set(label_index) - set(image_index),
        key=natural_sort_key,
    )

    if MAX_CASES_PER_DATASET is not None:
        matched_filenames = matched_filenames[
            :MAX_CASES_PER_DATASET
        ]

    logging.info('Image count: %d', len(image_index))
    logging.info('Label count: %d', len(label_index))
    logging.info(
        'Exact filename matches: %d',
        len(matched_filenames),
    )
    logging.info(
        'Images without a matching label: %d',
        len(images_without_labels),
    )
    logging.info(
        'Labels without a matching image: %d',
        len(labels_without_images),
    )

    failed_rows: List[Dict[str, object]] = []

    for filename in images_without_labels:
        failed_rows.append({
            "dataset": dataset.name,
            "ID": filename,
            "image_path": str(image_index[filename]),
            "label_path": "",
            "error_type": "MissingLabel",
            "error": 'No label with the same full filename was found.',
            "traceback": "",
        })

    for filename in labels_without_images:
        failed_rows.append({
            "dataset": dataset.name,
            "ID": filename,
            "image_path": "",
            "label_path": str(label_index[filename]),
            "error_type": "MissingImage",
            "error": 'No image with the same full filename was found.',
            "traceback": "",
        })

    if not matched_filenames:
        save_failed_cases(
            failed_rows,
            dataset.failed_csv,
        )
        raise RuntimeError(
            f'Dataset {dataset.name} has no matching image and label filenames.'
        )

    successful_rows: List[Dict[str, object]] = []

    multi_component_case_count = 0
    removed_noise_case_count = 0

    for case_index, filename in enumerate(
        matched_filenames,
        start=1,
    ):
        image_path = image_index[filename]
        label_path = label_index[filename]

        logging.info(
            '[%s] [%d/%d] Processing: %s',
            dataset.name,
            case_index,
            len(matched_filenames),
            filename,
        )

        try:
            mask_2d, metadata = read_case_mask(
                image_path=image_path,
                label_path=label_path,
            )

            micd = calculate_micd(mask_2d)

            row: Dict[str, object] = {
                "ID": filename,
                "Maximum_Inscribed_Circle_Diameter": micd,
            }
            successful_rows.append(row)

            if int(metadata["component_count"]) > 1:
                multi_component_case_count += 1

            if int(metadata["removed_component_pixels"]) > 0:
                removed_noise_case_count += 1
                logging.warning(
                    '[%s] %s has %d connected components; kept the largest and removed %d pixels.',
                    dataset.name,
                    filename,
                    metadata["component_count"],
                    metadata["removed_component_pixels"],
                )

            logging.info(
                '[%s] Success: %s | ROI pixels=%d | MICD=%.6f',
                dataset.name,
                filename,
                metadata["final_foreground_pixels"],
                micd,
            )

        except Exception as exc:
            failed_rows.append({
                "dataset": dataset.name,
                "ID": filename,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            logging.error(
                '[%s] Failed: %s | %s: %s',
                dataset.name,
                filename,
                type(exc).__name__,
                exc,
            )

        should_checkpoint = (
            case_index % CHECKPOINT_EVERY == 0
            or case_index == len(matched_filenames)
        )

        if should_checkpoint:
            checkpoint_dataframe = pd.DataFrame(
                successful_rows,
                columns=RESULT_COLUMNS,
            )

            save_dataframe_atomic(
                checkpoint_dataframe,
                dataset.output_csv,
            )

            save_failed_cases(
                failed_rows,
                dataset.failed_csv,
            )

            logging.info(
                '[%s] Saved checkpoint: successful=%d, failure records=%d',
                dataset.name,
                len(successful_rows),
                len(failed_rows),
            )

    final_dataframe = pd.DataFrame(
        successful_rows,
        columns=RESULT_COLUMNS,
    )

    if tuple(final_dataframe.columns) != RESULT_COLUMNS:
        raise RuntimeError(
            f'Dataset {dataset.name} has incorrect output column names or order.'
        )

    if final_dataframe.shape[1] != len(RESULT_COLUMNS):
        raise RuntimeError(
            f'Dataset {dataset.name} has an incorrect number of output columns: expected 2, actual {final_dataframe.shape[1]}'
        )

    save_dataframe_atomic(
        final_dataframe,
        dataset.output_csv,
    )

    save_failed_cases(
        failed_rows,
        dataset.failed_csv,
    )

    calculation_failure_count = sum(
        1
        for row in failed_rows
        if row["error_type"]
        not in ("MissingImage", "MissingLabel")
    )

    summary: Dict[str, object] = {
        "dataset": dataset.name,
        "image_count": len(image_index),
        "label_count": len(label_index),
        "matched_count": len(matched_filenames),
        "success_count": len(successful_rows),
        "calculation_failed_count": (
            calculation_failure_count
        ),
        "images_without_labels": (
            len(images_without_labels)
        ),
        "labels_without_images": (
            len(labels_without_images)
        ),
        "multi_component_case_count": (
            multi_component_case_count
        ),
        "removed_noise_case_count": (
            removed_noise_case_count
        ),
        "unit": "pixel",
        "output_csv": str(dataset.output_csv),
        "failed_csv": str(dataset.failed_csv),
        "status": (
            "success"
            if len(failed_rows) == 0
            else "partial_failure"
        ),
        "dataset_error": "",
    }

    logging.info(
        '[%s] Finished: successful=%d, failed calculations=%d, output=%s',
        dataset.name,
        len(successful_rows),
        calculation_failure_count,
        dataset.output_csv,
    )

    return summary






def validate_configuration() -> None:
    if len(DATASETS) != 1:
        raise RuntimeError(
            f'Exactly one dataset is required; actual={len(DATASETS)}'
        )

    if len(set(RESULT_COLUMNS)) != 2:
        raise RuntimeError('Duplicate output column names.')

    output_paths = [
        str(dataset.output_csv)
        for dataset in DATASETS
    ]

    if len(output_paths) != len(set(output_paths)):
        raise RuntimeError('Duplicate dataset output paths.')


def main() -> int:
    configure_logging()
    validate_configuration()

    logging.info("=" * 105)
    logging.info(
        "Computing MICD for 2D MaxROI masks (Interal_Test_Pre)"
    )
    logging.info("Python：%s", platform.python_version())
    logging.info("SimpleITK：%s", sitk.Version_VersionString())
    logging.info('Output unit: pixels.')
    logging.info(
        'Keep largest connected component: %s',
        KEEP_LARGEST_CONNECTED_COMPONENT,
    )
    logging.info(
        'Fill internal holes: %s',
        FILL_INTERNAL_HOLES,
    )
    logging.info(
        'Images and labels are matched by exact full filename.'
    )

    summaries: List[Dict[str, object]] = []

    for dataset in DATASETS:
        try:
            summaries.append(
                process_dataset(dataset)
            )

        except Exception as exc:
            logging.exception(
                'Dataset failed: %s | %s: %s',
                dataset.name,
                type(exc).__name__,
                exc,
            )

            summaries.append({
                "dataset": dataset.name,
                "image_count": "",
                "label_count": "",
                "matched_count": "",
                "success_count": 0,
                "calculation_failed_count": "",
                "images_without_labels": "",
                "labels_without_images": "",
                "multi_component_case_count": "",
                "removed_noise_case_count": "",
                "unit": "pixel",
                "output_csv": str(dataset.output_csv),
                "failed_csv": str(dataset.failed_csv),
                "status": "dataset_failure",
                "dataset_error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            })

    summary_dataframe = pd.DataFrame(
        summaries
    )

    save_dataframe_atomic(
        summary_dataframe,
        GLOBAL_SUMMARY_PATH,
    )

    total_success = int(
        pd.to_numeric(
            summary_dataframe["success_count"],
            errors="coerce",
        ).fillna(0).sum()
    )

    abnormal_datasets = summary_dataframe[
        summary_dataframe["status"] != "success"
    ]

    logging.info("=" * 105)
    logging.info('Finished processing Interal_Test_Pre.')
    logging.info('Total successful cases: %d', total_success)
    logging.info(
        'Number of failed datasets: %d',
        len(abnormal_datasets),
    )
    logging.info('Global summary: %s', GLOBAL_SUMMARY_PATH)
    logging.info('Global log: %s', GLOBAL_LOG_PATH)

    return 1 if len(abnormal_datasets) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
