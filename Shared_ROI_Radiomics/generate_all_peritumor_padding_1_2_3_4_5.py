




from __future__ import annotations

import os as _path_os

_RESEARCH_ROOT = _path_os.environ.get(
    "ANEUDSAPILOT_RESEARCH_ROOT",
    _path_os.path.abspath(_path_os.path.join(_path_os.path.dirname(__file__), "..", "data", "research")),
)


import csv
import logging
import os
import sys
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation






ROOT = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT')
)

PADDINGS: Tuple[int, ...] = (1, 2, 3, 4, 5)

EXPECTED_MAXROI_SHAPE = (512, 512, 1)
EXPECTED_WHOLEROI_SHAPE = (512, 512, 133)

STRICT_EXPECTED_SHAPE = True
STRICT_BINARY_SOURCE_LABEL = True
OUTPUT_DTYPE = np.uint8
OVERWRITE = True
VERIFY_AFTER_SAVE = True
AFFINE_ATOL = 1e-5
FLUSH_AUDIT_EACH_CASE = True

REPORT_DIR = ROOT / "Interal" / "Test" / "Pre"

AUDIT_CSV = REPORT_DIR / "padding_1_2_3_4_5_generation_audit.csv"
ERROR_CSV = REPORT_DIR / "padding_1_2_3_4_5_generation_errors.csv"
LOG_FILE = REPORT_DIR / "padding_1_2_3_4_5_generation.log"






@dataclass(frozen=True)
class CohortConfig:
    name: str
    base_dir: Path





























COHORTS: Tuple[CohortConfig, ...] = (
    CohortConfig(
        name="InteralTest_Pre",
        base_dir=ROOT / "Interal" / "Test" / "Pre",
    ),
)


@dataclass(frozen=True)
class RoiConfig:
    name: str
    source_folder: str
    padding_folder: str
    expected_shape: Tuple[int, int, int]


ROI_CONFIGS: Tuple[RoiConfig, ...] = (
    RoiConfig(
        name="MaxROI-Rad",
        source_folder="2D_labels",
        padding_folder="2D_padding",
        expected_shape=EXPECTED_MAXROI_SHAPE,
    ),
    RoiConfig(
        name="WholeROI-Rad",
        source_folder="3D_labels",
        padding_folder="3D_padding",
        expected_shape=EXPECTED_WHOLEROI_SHAPE,
    ),
)














INPLANE_4_CONNECTED = np.zeros((3, 3, 3), dtype=bool)
INPLANE_4_CONNECTED[1, 1, 1] = True
INPLANE_4_CONNECTED[0, 1, 1] = True
INPLANE_4_CONNECTED[2, 1, 1] = True
INPLANE_4_CONNECTED[1, 0, 1] = True
INPLANE_4_CONNECTED[1, 2, 1] = True






def configure_logging() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_nifti(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and (name.endswith(".nii.gz") or name.endswith(".nii"))


def list_nifti_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f'Input label directory does not exist: {directory}')

    files = sorted(
        (p for p in directory.iterdir() if is_nifti(p)),
        key=lambda p: p.name.casefold(),
    )

    if not files:
        raise RuntimeError(f'No NIfTI files found in the directory: {directory}')

    names = [p.name for p in files]
    if len(names) != len(set(names)):
        raise RuntimeError(f'Duplicate filename in the directory: {directory}')

    return files


def atomic_save_nifti(image: nib.Nifti1Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lower = output_path.name.lower()
    if lower.endswith(".nii.gz"):
        temp_name = (
            f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.nii.gz"
        )
    elif lower.endswith(".nii"):
        temp_name = (
            f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.nii"
        )
    else:
        raise ValueError(f'Not a NIfTI output filename: {output_path.name}')

    temp_path = output_path.with_name(temp_name)

    try:
        nib.save(image, str(temp_path))
        os.replace(str(temp_path), str(output_path))
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass






@dataclass
class LoadedLabel:
    image: nib.Nifti1Image
    original_mask: np.ndarray
    original_voxels: int
    unique_labels: Tuple[int, ...]


def load_and_validate_source_label(
    path: Path,
    expected_shape: Tuple[int, int, int],
    roi_name: str,
) -> LoadedLabel:
    img = nib.load(str(path), mmap=True)

    if len(img.shape) != 3:
        raise ValueError(
            f'{roi_name}: only 3D NIfTI is supported (MaxROI must also be single-slice 3D); actual shape={img.shape}'
        )

    shape = tuple(int(v) for v in img.shape)

    if STRICT_EXPECTED_SHAPE and shape != expected_shape:
        raise ValueError(
            f'{roi_name}: unexpected shape. Expected={expected_shape}, actual={shape}. Processing stopped for this case to avoid dilation along the wrong axis.'
        )

    data = np.asanyarray(img.dataobj)

    if data.size == 0:
        raise ValueError('The original label array is empty.')

    if not np.all(np.isfinite(data)):
        raise ValueError('The original label contains NaN or Inf.')

    rounded = np.rint(data)
    if not np.allclose(data, rounded, atol=1e-8, rtol=0):
        vals = np.unique(data)
        raise ValueError(f'The original label contains noninteger values: {vals[:20].tolist()}')

    int_data = rounded.astype(np.int16, copy=False)
    unique = tuple(int(v) for v in np.unique(int_data).tolist())

    if STRICT_BINARY_SOURCE_LABEL:
        unexpected = set(unique) - {0, 1}
        if unexpected:
            raise ValueError(
                f'The original label must contain only 0 and 1; actual unique_labels={unique}. Unexpected labels={sorted(unexpected)}. Verify that the original label is not a padding mask.'
            )
        original_mask = int_data == 1
    else:
        original_mask = int_data > 0

    original_voxels = int(np.count_nonzero(original_mask))
    if original_voxels == 0:
        raise ValueError('The original label has no ROI (label 1) voxels.')

    return LoadedLabel(
        image=img,
        original_mask=original_mask,
        original_voxels=original_voxels,
        unique_labels=unique,
    )






def one_step_inplane_dilation(mask: np.ndarray) -> np.ndarray:
    return binary_dilation(
        mask,
        structure=INPLANE_4_CONNECTED,
        iterations=1,
        border_value=0,
    )


def encode_padding(
    original_mask: np.ndarray,
    cumulative_dilated_mask: np.ndarray,
) -> np.ndarray:
    if original_mask.shape != cumulative_dilated_mask.shape:
        raise RuntimeError('The original and dilated shapes differ.')

    if not np.all(cumulative_dilated_mask[original_mask]):
        raise RuntimeError('The dilated mask does not retain the original ROI.')

    output = np.zeros(original_mask.shape, dtype=OUTPUT_DTYPE)
    output[cumulative_dilated_mask & ~original_mask] = 2
    output[original_mask] = 1
    return output


def make_output_nifti(
    source_img: nib.Nifti1Image,
    output_array: np.ndarray,
) -> nib.Nifti1Image:
    header = source_img.header.copy()
    header.set_data_dtype(OUTPUT_DTYPE)

    try:
        header.set_slope_inter(1.0, 0.0)
    except Exception:
        pass

    header["cal_min"] = 0
    header["cal_max"] = 2

    output_img = nib.Nifti1Image(
        output_array.astype(OUTPUT_DTYPE, copy=False),
        source_img.affine.copy(),
        header=header,
    )

    qform, qcode = source_img.get_qform(coded=True)
    sform, scode = source_img.get_sform(coded=True)

    if qform is not None:
        output_img.set_qform(qform, int(qcode))
    if sform is not None:
        output_img.set_sform(sform, int(scode))

    output_img.header.set_data_dtype(OUTPUT_DTYPE)
    return output_img






def verify_saved_output(
    output_path: Path,
    source_img: nib.Nifti1Image,
    expected_array: np.ndarray,
    original_mask: np.ndarray,
    previous_positive_mask: np.ndarray | None,
) -> Dict[str, object]:
    if not output_path.is_file():
        raise RuntimeError(f'Output file not found: {output_path}')

    saved = nib.load(str(output_path), mmap=False)
    saved_data = np.asanyarray(saved.dataobj)

    if tuple(saved.shape) != tuple(source_img.shape):
        raise RuntimeError(
            f'Shape changed after saving: source={source_img.shape}, saved={saved.shape}'
        )

    if not np.allclose(saved.affine, source_img.affine, atol=AFFINE_ATOL, rtol=0):
        raise RuntimeError('The saved affine differs from the original label affine.')

    if not np.array_equal(saved_data, expected_array):
        diff = int(np.count_nonzero(saved_data != expected_array))
        raise RuntimeError(
            f'Reloaded data differ from the expected data; diff_voxels={diff}'
        )

    values, counts = np.unique(saved_data, return_counts=True)
    unique_labels = tuple(int(v) for v in values.tolist())

    if set(unique_labels) - {0, 1, 2}:
        raise RuntimeError(f'The output has unexpected labels: {unique_labels}')

    label1_mask = saved_data == 1
    label2_mask = saved_data == 2

    if not np.array_equal(label1_mask, original_mask):
        diff = int(np.count_nonzero(label1_mask != original_mask))
        raise RuntimeError(
            f'Output label 1 differs from the original ROI; diff_voxels={diff}'
        )

    if np.any(label1_mask & label2_mask):
        raise RuntimeError('Output labels 1 and 2 overlap.')

    positive_mask = saved_data > 0

    if previous_positive_mask is not None:
        if np.any(previous_positive_mask & ~positive_mask):
            lost = int(np.count_nonzero(previous_positive_mask & ~positive_mask))
            raise RuntimeError(
                f'Padding is not nested; voxels lost relative to the previous level: {lost} foreground voxels'
            )

    count_map = {
        int(v): int(c)
        for v, c in zip(values.tolist(), counts.tolist())
    }

    return {
        "unique_labels": unique_labels,
        "label_0_voxels": count_map.get(0, 0),
        "label_1_voxels": count_map.get(1, 0),
        "label_2_voxels": count_map.get(2, 0),
        "positive_voxels": int(np.count_nonzero(positive_mask)),
        "positive_mask": positive_mask,
    }






AUDIT_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "timestamp",
    "cohort",
    "roi_type",
    "source_file",
    "source_path",
    "padding",
    "output_path",
    "status",
    "source_shape",
    "source_dtype",
    "source_unique_labels",
    "source_roi_voxels",
    "output_unique_labels",
    "label_0_voxels",
    "label_1_voxels",
    "label_2_voxels",
    "positive_voxels",
    "label1_exactly_preserved",
    "cumulative_nested",
    "affine_preserved",
    "overwrite",
    "message",
    "error_type",
    "traceback",
)


def write_csv_atomic(
    output_path: Path,
    rows: Iterable[Dict[str, object]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_list = list(rows)

    temp_path = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )

    try:
        with temp_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=AUDIT_COLUMNS,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(row_list)

        os.replace(str(temp_path), str(output_path))

    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def flush_reports(rows: Sequence[Dict[str, object]]) -> None:
    write_csv_atomic(AUDIT_CSV, rows)
    errors = [row for row in rows if row.get("status") == "error"]
    write_csv_atomic(ERROR_CSV, errors)






def process_case(
    run_id: str,
    cohort: CohortConfig,
    roi: RoiConfig,
    source_path: Path,
) -> List[Dict[str, object]]:
    case_rows: List[Dict[str, object]] = []

    loaded = load_and_validate_source_label(
        source_path,
        expected_shape=roi.expected_shape,
        roi_name=roi.name,
    )

    source_img = loaded.image
    original_mask = loaded.original_mask

    cumulative = original_mask.copy()
    previous_positive_mask: np.ndarray | None = None
    previous_label2_count = -1

    for padding in PADDINGS:
        output_dir = (
            cohort.base_dir
            / "3D_padding&2D_padding"
            / roi.padding_folder
            / f"labels_padding_{padding}"
        )
        output_path = output_dir / source_path.name

        row: Dict[str, object] = {
            "run_id": run_id,
            "timestamp": now_string(),
            "cohort": cohort.name,
            "roi_type": roi.name,
            "source_file": source_path.name,
            "source_path": str(source_path),
            "padding": padding,
            "output_path": str(output_path),
            "status": "error",
            "source_shape": str(tuple(source_img.shape)),
            "source_dtype": str(source_img.get_data_dtype()),
            "source_unique_labels": str(loaded.unique_labels),
            "source_roi_voxels": loaded.original_voxels,
            "overwrite": OVERWRITE,
            "message": "",
            "error_type": "",
            "traceback": "",
        }

        try:
            cumulative = one_step_inplane_dilation(cumulative)

            output_array = encode_padding(
                original_mask=original_mask,
                cumulative_dilated_mask=cumulative,
            )

            label1_count = int(np.count_nonzero(output_array == 1))
            label2_count = int(np.count_nonzero(output_array == 2))

            if label1_count != loaded.original_voxels:
                raise RuntimeError(
                    f'padding_{padding}: label 1 voxel count changed. Original={loaded.original_voxels}, output={label1_count}'
                )

            if label2_count < previous_label2_count:
                raise RuntimeError(
                    f'padding_{padding}: the label 2 voxel count decreased. Previous={previous_label2_count}, current={label2_count}'
                )

            previous_label2_count = label2_count

            if output_path.exists() and not OVERWRITE:
                raise FileExistsError(
                    f'Output exists and OVERWRITE=False: {output_path}'
                )

            output_img = make_output_nifti(
                source_img=source_img,
                output_array=output_array,
            )

            atomic_save_nifti(output_img, output_path)

            if VERIFY_AFTER_SAVE:
                checked = verify_saved_output(
                    output_path=output_path,
                    source_img=source_img,
                    expected_array=output_array,
                    original_mask=original_mask,
                    previous_positive_mask=previous_positive_mask,
                )

                previous_positive_mask = checked["positive_mask"]

                row.update({
                    "output_unique_labels": str(checked["unique_labels"]),
                    "label_0_voxels": checked["label_0_voxels"],
                    "label_1_voxels": checked["label_1_voxels"],
                    "label_2_voxels": checked["label_2_voxels"],
                    "positive_voxels": checked["positive_voxels"],
                    "label1_exactly_preserved": True,
                    "cumulative_nested": True,
                    "affine_preserved": True,
                })
            else:
                previous_positive_mask = output_array > 0
                values, counts = np.unique(output_array, return_counts=True)
                count_map = {
                    int(v): int(c)
                    for v, c in zip(values.tolist(), counts.tolist())
                }

                row.update({
                    "output_unique_labels": str(
                        tuple(int(v) for v in values.tolist())
                    ),
                    "label_0_voxels": count_map.get(0, 0),
                    "label_1_voxels": count_map.get(1, 0),
                    "label_2_voxels": count_map.get(2, 0),
                    "positive_voxels": int(np.count_nonzero(output_array > 0)),
                    "label1_exactly_preserved": True,
                    "cumulative_nested": True,
                    "affine_preserved": True,
                })

            row.update({
                "status": "success",
                "message": (
                    f"padding_{padding} generated and verified; label1={row['label_1_voxels']}; label2={row['label_2_voxels']}"
                ),
                "error_type": "",
                "traceback": "",
            })

            logging.info(
                "SUCCESS | %s | %s | %s | padding_%d | label1=%d | label2=%d",
                cohort.name,
                roi.name,
                source_path.name,
                padding,
                int(row["label_1_voxels"]),
                int(row["label_2_voxels"]),
            )

        except Exception as exc:
            row.update({
                "status": "error",
                "message": str(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            })

            logging.error(
                "FAILED | %s | %s | %s | padding_%d | %s",
                cohort.name,
                roi.name,
                source_path.name,
                padding,
                exc,
            )

            case_rows.append(row)
            break

        case_rows.append(row)

    return case_rows






def validate_configuration() -> None:
    if PADDINGS != (1, 2, 3, 4, 5):
        raise RuntimeError(
            f'PADDINGS must be exactly (1, 2, 3, 4, 5); current={PADDINGS}'
        )

    expected_cross = np.array(
        [
            [False, True,  False],
            [True,  True,  True ],
            [False, True,  False],
        ],
        dtype=bool,
    )

    if not np.array_equal(INPLANE_4_CONNECTED[:, :, 1], expected_cross):
        raise RuntimeError('Invalid 2D 4-connectivity structuring element.')

    if np.any(INPLANE_4_CONNECTED[:, :, 0]):
        raise RuntimeError('Invalid structuring element: dilation extended in the Z-1 direction.')

    if np.any(INPLANE_4_CONNECTED[:, :, 2]):
        raise RuntimeError('Invalid structuring element: dilation extended in the Z+1 direction.')

    seen_sources = set()
    seen_output_roots = set()

    for cohort in COHORTS:
        for roi in ROI_CONFIGS:
            source_dir = cohort.base_dir / roi.source_folder
            source_key = os.path.normcase(os.path.normpath(str(source_dir)))

            if source_key in seen_sources:
                raise RuntimeError(f'Duplicate input directory: {source_dir}')
            seen_sources.add(source_key)

            output_root = (
                cohort.base_dir
                / "3D_padding&2D_padding"
                / roi.padding_folder
            )
            output_key = os.path.normcase(
                os.path.normpath(str(output_root))
            )

            if output_key in seen_output_roots:
                raise RuntimeError(f'Duplicate output root: {output_root}')
            seen_output_roots.add(output_key)






def main() -> int:
    configure_logging()
    validate_configuration()

    run_id = uuid.uuid4().hex[:12]
    all_rows: List[Dict[str, object]] = []

    logging.info("=" * 120)
    logging.info('Generating padding levels 1-5 for MaxROI-Rad and WholeROI-Rad.')
    logging.info("ROOT                 : %s", ROOT)
    logging.info("Run ID               : %s", run_id)
    logging.info("Cohorts              : %d", len(COHORTS))
    logging.info("ROI types            : %d", len(ROI_CONFIGS))
    logging.info("Padding levels       : %s", PADDINGS)
    logging.info("Strict shape         : %s", STRICT_EXPECTED_SHAPE)
    logging.info("Overwrite            : %s", OVERWRITE)
    logging.info("Verify after save    : %s", VERIFY_AFTER_SAVE)
    logging.info("Dilation             : in-plane 4-connected")
    logging.info("Z dilation           : NEVER")
    logging.info("=" * 120)

    total_source_cases = 0
    successful_source_cases = 0
    failed_source_cases = 0
    dataset_level_errors = 0

    for cohort in COHORTS:
        logging.info("")
        logging.info("#" * 120)
        logging.info("COHORT: %s", cohort.name)
        logging.info("BASE  : %s", cohort.base_dir)
        logging.info("#" * 120)

        for roi in ROI_CONFIGS:
            source_dir = cohort.base_dir / roi.source_folder

            logging.info("-" * 120)
            logging.info("ROI type     : %s", roi.name)
            logging.info("Source labels: %s", source_dir)

            try:
                source_files = list_nifti_files(source_dir)
            except Exception as exc:
                dataset_level_errors += 1

                row = {
                    "run_id": run_id,
                    "timestamp": now_string(),
                    "cohort": cohort.name,
                    "roi_type": roi.name,
                    "source_file": "",
                    "source_path": str(source_dir),
                    "padding": "",
                    "output_path": "",
                    "status": "error",
                    "message": f'Dataset error: {exc}',
                    "error_type": type(exc).__name__,
                    "traceback": traceback.format_exc(),
                    "overwrite": OVERWRITE,
                }
                all_rows.append(row)
                logging.exception(
                    'Dataset failure | %s | %s',
                    cohort.name,
                    roi.name,
                )
                flush_reports(all_rows)
                continue

            total_source_cases += len(source_files)

            for padding in PADDINGS:
                (
                    cohort.base_dir
                    / "3D_padding&2D_padding"
                    / roi.padding_folder
                    / f"labels_padding_{padding}"
                ).mkdir(parents=True, exist_ok=True)

            logging.info('Found %d original label files.', len(source_files))

            for index, source_path in enumerate(source_files, start=1):
                logging.info(
                    "[%d/%d] %s | %s | %s",
                    index,
                    len(source_files),
                    cohort.name,
                    roi.name,
                    source_path.name,
                )

                try:
                    rows = process_case(
                        run_id=run_id,
                        cohort=cohort,
                        roi=roi,
                        source_path=source_path,
                    )
                    all_rows.extend(rows)

                    case_success = (
                        len(rows) == len(PADDINGS)
                        and all(
                            row.get("status") == "success"
                            for row in rows
                        )
                    )

                    if case_success:
                        successful_source_cases += 1
                    else:
                        failed_source_cases += 1

                except Exception as exc:
                    failed_source_cases += 1
                    all_rows.append({
                        "run_id": run_id,
                        "timestamp": now_string(),
                        "cohort": cohort.name,
                        "roi_type": roi.name,
                        "source_file": source_path.name,
                        "source_path": str(source_path),
                        "padding": "",
                        "output_path": "",
                        "status": "error",
                        "message": str(exc),
                        "error_type": type(exc).__name__,
                        "traceback": traceback.format_exc(),
                        "overwrite": OVERWRITE,
                    })

                    logging.exception(
                        'Case failure | %s | %s | %s',
                        cohort.name,
                        roi.name,
                        source_path.name,
                    )

                if FLUSH_AUDIT_EACH_CASE:
                    flush_reports(all_rows)

    flush_reports(all_rows)

    successful_padding_files = sum(
        row.get("status") == "success"
        for row in all_rows
    )
    failed_records = sum(
        row.get("status") == "error"
        for row in all_rows
    )

    expected_padding_files = total_source_cases * len(PADDINGS)

    logging.info("")
    logging.info("=" * 120)
    logging.info('Finished processing all cases.')
    logging.info('Original label cases: %d', total_source_cases)
    logging.info('Fully successful cases: %d', successful_source_cases)
    logging.info('Failed cases: %d', failed_source_cases)
    logging.info('Expected padding files: %d', expected_padding_files)
    logging.info('Successful padding files: %d', successful_padding_files)
    logging.info('Error records: %d', failed_records)
    logging.info('Dataset errors: %d', dataset_level_errors)
    logging.info("Audit CSV              : %s", AUDIT_CSV)
    logging.info("Error CSV              : %s", ERROR_CSV)
    logging.info("Log                    : %s", LOG_FILE)
    logging.info("=" * 120)

    if failed_records == 0:
        logging.info(
            'SUCCESS: Padding levels 1-5 were generated for all discovered original labels; all saved outputs passed validation.'
        )
        return 0

    logging.error('Failures were recorded. Check: %s', ERROR_CSV)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nInterrupted by the user.', file=sys.stderr)
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
