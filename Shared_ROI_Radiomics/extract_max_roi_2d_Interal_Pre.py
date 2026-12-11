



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
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to






INPUT_3D_IMAGES_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '3D_images')
)

INPUT_3D_LABELS_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '3D_labels')
)

OUTPUT_2D_IMAGES_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '2D_images')
)

OUTPUT_2D_LABELS_DIR = Path(
    _path_os.path.join(_RESEARCH_ROOT, 'Data', 'Max_ROI_2D_CUT', '2D_CUT', 'Interal', 'Test', 'Pre', '2D_labels')
)

REPORT_DIR = OUTPUT_2D_LABELS_DIR.parent
MANIFEST_CSV = REPORT_DIR / "max_roi_2d_manifest.csv"
FAILED_CSV = REPORT_DIR / "max_roi_2d_failed_cases.csv"
LOG_FILE = REPORT_DIR / "max_roi_2d_extraction.log"






DATASET_NAME = "Interal_Pre_Test"


CANONICALIZE_TO_RAS = True



RESAMPLE_LABEL_TO_IMAGE_IF_NEEDED = True


AFFINE_ATOL = 1e-3


EXPECTED_SLICE_COUNT = 133



TARGET_LABEL_VALUES: Optional[Tuple[int, ...]] = None


TIE_BREAK_RULE = "centroid"


OVERWRITE = True



REQUIRE_EXACT_SAME_FILENAME = True


SAVE_LABEL_AS_UINT8 = True


VERIFY_SAVED_OUTPUTS = True






def configure_logging() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)






def is_nifti_file(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and (name.endswith(".nii.gz") or name.endswith(".nii"))


def strip_nifti_suffix(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return filename[:-7]
    if lower.endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def build_case_index(directory: Path) -> Dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f'Directory not found: {directory}')

    index: Dict[str, Path] = {}
    duplicates: Dict[str, List[Path]] = {}

    for path in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if not is_nifti_file(path):
            continue

        case_id = strip_nifti_suffix(path.name)
        if not case_id.strip():
            raise ValueError(f'Empty case ID found: {path}')

        if case_id in index:
            duplicates.setdefault(case_id, [index[case_id]]).append(path)
        else:
            index[case_id] = path

    if duplicates:
        lines = []
        for case_id, paths in sorted(duplicates.items()):
            lines.append(f"{case_id}: " + " | ".join(str(p) for p in paths))
        raise RuntimeError(
            'Duplicate case IDs prevent safe image and label matching:\n' + "\n".join(lines)
        )

    return index






def load_nifti_3d(path: Path) -> nib.spatialimages.SpatialImage:
    try:
        img = nib.load(str(path), mmap=True)
    except Exception as exc:
        raise RuntimeError(f'Failed to read NIfTI: {path}\n{exc}') from exc

    if len(img.shape) != 3:
        raise ValueError(f'Only 3D NIfTI is supported: {path}; shape={img.shape}')

    if any(int(v) <= 0 for v in img.shape):
        raise ValueError(f'Invalid NIfTI shape: {path}; shape={img.shape}')

    if CANONICALIZE_TO_RAS:
        img = nib.as_closest_canonical(img)

    return img


def geometries_match(image_img, label_img) -> bool:
    return (
        tuple(image_img.shape) == tuple(label_img.shape)
        and np.allclose(
            image_img.affine,
            label_img.affine,
            atol=AFFINE_ATOL,
            rtol=0.0,
        )
    )


def align_label_to_image(image_img, label_img):
    if geometries_match(image_img, label_img):
        return label_img, False

    if not RESAMPLE_LABEL_TO_IMAGE_IF_NEEDED:
        raise ValueError(
            f'Image and label geometry differ, and automatic alignment is disabled.\nImage shape={image_img.shape}\nlabel shape={label_img.shape}\nimage affine=\n{image_img.affine}\nlabel affine=\n{label_img.affine}'
        )

    logging.warning(
        'Image and label geometry differ; resampling the label into image space with nearest-neighbor interpolation.'
    )

    aligned = resample_from_to(
        label_img,
        (image_img.shape, image_img.affine),
        order=0,           
        mode="constant",
        cval=0,
    )

    if not geometries_match(image_img, aligned):
        raise RuntimeError('The label geometry still differs from the image geometry after resampling.')

    return aligned, True


def validate_image_data(image_img, path: Path) -> None:
    data = np.asanyarray(image_img.dataobj)
    if not np.all(np.isfinite(data)):
        n_bad = int(np.count_nonzero(~np.isfinite(data)))
        raise ValueError(f'3D image contains NaN or Inf: {path}; bad_voxels={n_bad}')


def validate_label_data(label_img, path: Path) -> np.ndarray:
    data = np.asanyarray(label_img.dataobj)

    if not np.all(np.isfinite(data)):
        n_bad = int(np.count_nonzero(~np.isfinite(data)))
        raise ValueError(f'3D label contains NaN or Inf: {path}; bad_voxels={n_bad}')

    rounded = np.rint(data)
    if not np.allclose(data, rounded, atol=1e-5, rtol=0.0):
        raise ValueError(f'3D label contains noninteger label values: {path}')

    if rounded.min() < 0:
        raise ValueError(f'3D label contains negative label values: {path}; min={rounded.min()}')

    return rounded.astype(np.int64, copy=False)


def get_binary_roi(label_int: np.ndarray) -> np.ndarray:
    if TARGET_LABEL_VALUES is None:
        binary = label_int > 0
    else:
        binary = np.isin(label_int, TARGET_LABEL_VALUES)

    if not np.any(binary):
        raise ValueError('Label is empty: no ROI foreground voxels were found.')

    return binary


def affine_orientation(img) -> str:
    return "".join(nib.aff2axcodes(img.affine))


def voxel_sizes(img) -> Tuple[float, float, float]:
    zooms = img.header.get_zooms()[:3]
    return float(zooms[0]), float(zooms[1]), float(zooms[2])






def select_slice_axis(shape: Sequence[int]) -> int:

    expected_axes = [
        axis for axis, size in enumerate(shape)
        if int(size) == EXPECTED_SLICE_COUNT
    ]

    if len(expected_axes) == 1:
        return expected_axes[0]

    if len(expected_axes) > 1:
        raise ValueError(
            f'Cannot uniquely determine the slice axis: shape={tuple(shape)} has multiple axes of length {EXPECTED_SLICE_COUNT}: {expected_axes}'
        )

    min_size = min(int(v) for v in shape)
    min_axes = [axis for axis, size in enumerate(shape) if int(size) == min_size]

    if len(min_axes) == 1:
        logging.warning(
            'Shape %s has no axis of length %d; using the uniquely shortest axis, axis=%d.',
            tuple(shape),
            EXPECTED_SLICE_COUNT,
            min_axes[0],
        )
        return min_axes[0]

    raise ValueError(
        f'Cannot uniquely determine the slice axis: shape={tuple(shape)}, expected_axes={expected_axes}, min_axes={min_axes}'
    )


def find_max_roi_slice(
    binary_roi: np.ndarray,
    slice_axis: int,
) -> Tuple[int, int, List[int], float]:

    reduce_axes = tuple(axis for axis in range(3) if axis != slice_axis)
    areas = np.count_nonzero(binary_roi, axis=reduce_axes).astype(np.int64)

    if areas.size == 0:
        raise ValueError('Cannot compute slice area: areas is empty.')

    max_area = int(areas.max())
    if max_area <= 0:
        raise ValueError('Label is empty: ROI area is zero on every slice.')

    tied_indices = np.flatnonzero(areas == max_area).astype(int).tolist()

    foreground_coords = np.where(binary_roi)
    centroid = float(np.mean(foreground_coords[slice_axis]))

    if len(tied_indices) == 1:
        best_index = tied_indices[0]
    elif TIE_BREAK_RULE == "first":
        best_index = tied_indices[0]
    elif TIE_BREAK_RULE == "centroid":
        best_index = min(
            tied_indices,
            key=lambda idx: (abs(float(idx) - centroid), idx),
        )
    else:
        raise ValueError(f'Unknown TIE_BREAK_RULE: {TIE_BREAK_RULE}')


    if int(areas[best_index]) != max_area:
        raise RuntimeError('Internal error: the selected slice does not have the largest ROI area.')

    return best_index, max_area, tied_indices, centroid


def extract_singleton_slice(img, axis: int, index: int):

    if index < 0 or index >= img.shape[axis]:
        raise IndexError(
            f'Slice index={index} is out of range for axis={axis} range [0, {img.shape[axis]})'
        )

    slicing = [slice(None), slice(None), slice(None)]
    slicing[axis] = slice(index, index + 1)
    return img.slicer[tuple(slicing)]






def make_label_output_image(label_slice) -> nib.Nifti1Image:
    data = np.asanyarray(label_slice.dataobj)

    if not np.all(np.isfinite(data)):
        raise ValueError('The output label slice contains NaN or Inf.')

    rounded = np.rint(data)
    if not np.allclose(data, rounded, atol=1e-5, rtol=0.0):
        raise ValueError('The output label slice contains noninteger values.')

    if SAVE_LABEL_AS_UINT8:
        if rounded.min() < 0 or rounded.max() > 255:
            raise ValueError(
                f'Label values exceed the uint8 range: min={rounded.min()}, max={rounded.max()}'
            )
        output_data = rounded.astype(np.uint8)
    else:
        output_data = rounded.astype(np.int16)

    header = label_slice.header.copy()
    header.set_data_dtype(output_data.dtype)

    return nib.Nifti1Image(
        output_data,
        label_slice.affine,
        header=header,
    )


def temporary_nifti_path(output_path: Path) -> Path:
    name_lower = output_path.name.lower()
    pid = os.getpid()

    if name_lower.endswith(".nii.gz"):
        base = output_path.name[:-7]
        return output_path.with_name(f".{base}.{pid}.tmp.nii.gz")

    if name_lower.endswith(".nii"):
        base = output_path.name[:-4]
        return output_path.with_name(f".{base}.{pid}.tmp.nii")

    raise ValueError(f'Output path is not a NIfTI filename: {output_path}')


def save_nifti_atomic(img, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not OVERWRITE:
        raise FileExistsError(f'Output exists and OVERWRITE=False: {output_path}')

    temp_path = temporary_nifti_path(output_path)

    try:
        nib.save(img, str(temp_path))
        os.replace(str(temp_path), str(output_path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def verify_saved_pair(
    output_image_path: Path,
    output_label_path: Path,
    expected_shape: Tuple[int, int, int],
    expected_affine: np.ndarray,
    expected_max_area: int,
) -> None:
    if not output_image_path.is_file():
        raise RuntimeError(f'Failed to save the output image: {output_image_path}')
    if not output_label_path.is_file():
        raise RuntimeError(f'Failed to save the output label: {output_label_path}')

    image_check = nib.load(str(output_image_path), mmap=True)
    label_check = nib.load(str(output_label_path), mmap=True)

    if tuple(image_check.shape) != expected_shape:
        raise RuntimeError(
            f'The saved image shape is incorrect: {image_check.shape} != {expected_shape}'
        )
    if tuple(label_check.shape) != expected_shape:
        raise RuntimeError(
            f'The saved label shape is incorrect: {label_check.shape} != {expected_shape}'
        )

    if not np.allclose(image_check.affine, expected_affine, atol=AFFINE_ATOL, rtol=0.0):
        raise RuntimeError('The saved image affine differs from the expected affine.')
    if not np.allclose(label_check.affine, expected_affine, atol=AFFINE_ATOL, rtol=0.0):
        raise RuntimeError('The saved label affine differs from the expected affine.')

    if not np.allclose(image_check.affine, label_check.affine, atol=AFFINE_ATOL, rtol=0.0):
        raise RuntimeError('The saved 2D image and label affines differ.')

    label_data = np.asanyarray(label_check.dataobj)
    if not np.all(np.isfinite(label_data)):
        raise RuntimeError('The saved 2D label contains NaN or Inf.')

    label_roi = label_data > 0 if TARGET_LABEL_VALUES is None else np.isin(
        np.rint(label_data).astype(np.int64), TARGET_LABEL_VALUES
    )
    actual_area = int(np.count_nonzero(label_roi))

    if actual_area != expected_max_area:
        raise RuntimeError(
            f'ROI area changed after saving: actual={actual_area}, expected={expected_max_area}'
        )






MANIFEST_COLUMNS = (
    "dataset",
    "case_id",
    "input_image_3d",
    "input_label_3d",
    "output_image_2d",
    "output_label_2d",
    "input_image_shape",
    "input_label_shape_before_alignment",
    "aligned_label_shape",
    "output_shape",
    "orientation_after_canonicalization",
    "slice_axis",
    "slice_index",
    "max_roi_area_pixels",
    "tied_max_slice_count",
    "tied_max_slice_indices",
    "roi_centroid_on_slice_axis",
    "label_resampled_to_image",
    "label_values_3d",
    "label_values_2d",
    "voxel_size_x",
    "voxel_size_y",
    "voxel_size_z",
    "status",
    "error",
)


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)

    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=MANIFEST_COLUMNS,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temp_path), str(path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def format_values(values: np.ndarray, max_items: int = 30) -> str:
    values = np.asarray(values).ravel()
    if len(values) <= max_items:
        return ";".join(str(v) for v in values.tolist())
    head = ";".join(str(v) for v in values[:max_items].tolist())
    return f"{head};... (n={len(values)})"






def process_case(
    case_id: str,
    image_path: Path,
    label_path: Path,
) -> Dict[str, object]:


    output_image_path = OUTPUT_2D_IMAGES_DIR / image_path.name
    output_label_path = OUTPUT_2D_LABELS_DIR / label_path.name

    base_row: Dict[str, object] = {
        "dataset": DATASET_NAME,
        "case_id": case_id,
        "input_image_3d": str(image_path),
        "input_label_3d": str(label_path),
        "output_image_2d": str(output_image_path),
        "output_label_2d": str(output_label_path),
        "status": "failed",
        "error": "",
    }

    try:
        if REQUIRE_EXACT_SAME_FILENAME and image_path.name != label_path.name:
            raise ValueError(
                f'Image and label filenames do not match exactly.\nImage={image_path.name}\nlabel={label_path.name}'
            )

        image_img = load_nifti_3d(image_path)
        label_img_raw = load_nifti_3d(label_path)

        input_image_shape = tuple(int(v) for v in image_img.shape)
        input_label_shape_before = tuple(int(v) for v in label_img_raw.shape)

        validate_image_data(image_img, image_path)
        label_img, was_resampled = align_label_to_image(image_img, label_img_raw)

        label_int = validate_label_data(label_img, label_path)
        binary_roi = get_binary_roi(label_int)

        slice_axis = select_slice_axis(label_img.shape)
        best_index, max_area, tied_indices, roi_centroid = find_max_roi_slice(
            binary_roi,
            slice_axis,
        )

        image_slice = extract_singleton_slice(image_img, slice_axis, best_index)
        label_slice = extract_singleton_slice(label_img, slice_axis, best_index)
        label_output_img = make_label_output_image(label_slice)

        if tuple(image_slice.shape) != tuple(label_output_img.shape):
            raise RuntimeError(
                f'Image and label shapes differ after extraction: {image_slice.shape} vs {label_output_img.shape}'
            )

        if not np.allclose(
            image_slice.affine,
            label_output_img.affine,
            atol=AFFINE_ATOL,
            rtol=0.0,
        ):
            raise RuntimeError('Image and label affines differ after extraction.')

        output_label_data = np.asanyarray(label_output_img.dataobj)
        output_roi = (
            output_label_data > 0
            if TARGET_LABEL_VALUES is None
            else np.isin(
                np.rint(output_label_data).astype(np.int64),
                TARGET_LABEL_VALUES,
            )
        )
        output_roi_area = int(np.count_nonzero(output_roi))

        if output_roi_area != max_area:
            raise RuntimeError(
                f'Extracted slice ROI area verification failed: output={output_roi_area}, expected={max_area}'
            )


        save_nifti_atomic(image_slice, output_image_path)
        save_nifti_atomic(label_output_img, output_label_path)

        if VERIFY_SAVED_OUTPUTS:
            verify_saved_pair(
                output_image_path=output_image_path,
                output_label_path=output_label_path,
                expected_shape=tuple(int(v) for v in image_slice.shape),
                expected_affine=image_slice.affine,
                expected_max_area=max_area,
            )

        vx, vy, vz = voxel_sizes(image_img)
        label_values_3d = np.unique(label_int)
        label_values_2d = np.unique(output_label_data)

        base_row.update(
            {
                "input_image_shape": "x".join(map(str, input_image_shape)),
                "input_label_shape_before_alignment": "x".join(
                    map(str, input_label_shape_before)
                ),
                "aligned_label_shape": "x".join(map(str, label_img.shape)),
                "output_shape": "x".join(map(str, image_slice.shape)),
                "orientation_after_canonicalization": affine_orientation(image_img),
                "slice_axis": slice_axis,
                "slice_index": best_index,
                "max_roi_area_pixels": max_area,
                "tied_max_slice_count": len(tied_indices),
                "tied_max_slice_indices": ";".join(map(str, tied_indices)),
                "roi_centroid_on_slice_axis": f"{roi_centroid:.6f}",
                "label_resampled_to_image": was_resampled,
                "label_values_3d": format_values(label_values_3d),
                "label_values_2d": format_values(label_values_2d),
                "voxel_size_x": vx,
                "voxel_size_y": vy,
                "voxel_size_z": vz,
                "status": "success",
                "error": "",
            }
        )

        logging.info(
            "SUCCESS | %s | axis=%d | slice=%d | max ROI=%d px | output=%s",
            case_id,
            slice_axis,
            best_index,
            max_area,
            output_image_path.name,
        )

    except Exception as exc:
        base_row["error"] = f"{exc}\n{traceback.format_exc()}"
        logging.error("FAILED  | %s | %s", case_id, exc)

    return base_row






def validate_configuration() -> None:
    if INPUT_3D_IMAGES_DIR.resolve() == OUTPUT_2D_IMAGES_DIR.resolve():
        raise RuntimeError('The 3D_images input directory must differ from the 2D_images output directory.')
    if INPUT_3D_LABELS_DIR.resolve() == OUTPUT_2D_LABELS_DIR.resolve():
        raise RuntimeError('The 3D_labels input directory must differ from the 2D_labels output directory.')
    if OUTPUT_2D_IMAGES_DIR.resolve() == OUTPUT_2D_LABELS_DIR.resolve():
        raise RuntimeError('The output directories for 2D_images and 2D_labels must differ.')


def main() -> int:
    configure_logging()
    validate_configuration()

    logging.info("=" * 100)
    logging.info('Starting 2D MaxROI slice extraction.')
    logging.info("Dataset      : %s", DATASET_NAME)
    logging.info("3D images    : %s", INPUT_3D_IMAGES_DIR)
    logging.info("3D labels    : %s", INPUT_3D_LABELS_DIR)
    logging.info("2D images    : %s", OUTPUT_2D_IMAGES_DIR)
    logging.info("2D labels    : %s", OUTPUT_2D_LABELS_DIR)
    logging.info("RAS          : %s", CANONICALIZE_TO_RAS)
    logging.info("Resample lbl : %s", RESAMPLE_LABEL_TO_IMAGE_IF_NEEDED)
    logging.info("Expected Z   : %d", EXPECTED_SLICE_COUNT)
    logging.info("Tie break    : %s", TIE_BREAK_RULE)
    logging.info("Overwrite    : %s", OVERWRITE)
    logging.info("=" * 100)

    OUTPUT_2D_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_2D_LABELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        image_index = build_case_index(INPUT_3D_IMAGES_DIR)
        label_index = build_case_index(INPUT_3D_LABELS_DIR)
    except Exception:
        logging.exception('Failed to build the case index.')
        return 2

    if not image_index:
        logging.error('No NIfTI files found in 3D_images.')
        return 2
    if not label_index:
        logging.error('No NIfTI files found in 3D_labels.')
        return 2

    image_ids = set(image_index)
    label_ids = set(label_index)
    matched_ids = sorted(image_ids & label_ids)
    labels_without_images = sorted(label_ids - image_ids)
    images_without_labels = sorted(image_ids - label_ids)

    logging.info(
        'Case counts | images=%d | labels=%d | matched=%d | label_without_image=%d | image_without_label=%d',
        len(image_index),
        len(label_index),
        len(matched_ids),
        len(labels_without_images),
        len(images_without_labels),
    )

    rows: List[Dict[str, object]] = []


    for case_id in labels_without_images:
        label_path = label_index[case_id]
        rows.append(
            {
                "dataset": DATASET_NAME,
                "case_id": case_id,
                "input_image_3d": "",
                "input_label_3d": str(label_path),
                "output_image_2d": "",
                "output_label_2d": "",
                "status": "failed",
                "error": 'No matching 3D image found.',
            }
        )
        logging.error('FAILED  | %s | No matching 3D image found.', case_id)


    for case_id in images_without_labels:
        image_path = image_index[case_id]
        rows.append(
            {
                "dataset": DATASET_NAME,
                "case_id": case_id,
                "input_image_3d": str(image_path),
                "input_label_3d": "",
                "output_image_2d": "",
                "output_label_2d": "",
                "status": "failed",
                "error": 'No matching 3D label found.',
            }
        )
        logging.error('FAILED  | %s | No matching 3D label found.', case_id)

    if not matched_ids:
        write_csv(MANIFEST_CSV, rows)
        write_csv(FAILED_CSV, rows)
        logging.error('No image and label cases could be matched.')
        return 2

    for i, case_id in enumerate(matched_ids, start=1):
        logging.info("[%d/%d] Processing: %s", i, len(matched_ids), case_id)
        row = process_case(
            case_id=case_id,
            image_path=image_index[case_id],
            label_path=label_index[case_id],
        )
        rows.append(row)


        write_csv(MANIFEST_CSV, rows)
        write_csv(
            FAILED_CSV,
            [r for r in rows if r.get("status") != "success"],
        )

    success_rows = [r for r in rows if r.get("status") == "success"]
    failed_rows = [r for r in rows if r.get("status") != "success"]


    output_image_files = [p for p in OUTPUT_2D_IMAGES_DIR.iterdir() if is_nifti_file(p)]
    output_label_files = [p for p in OUTPUT_2D_LABELS_DIR.iterdir() if is_nifti_file(p)]

    logging.info("=" * 100)
    logging.info('Processing complete.')
    logging.info("Matched cases : %d", len(matched_ids))
    logging.info("Success       : %d", len(success_rows))
    logging.info("Failed        : %d", len(failed_rows))
    logging.info("2D images now : %d", len(output_image_files))
    logging.info("2D labels now : %d", len(output_label_files))
    logging.info("Manifest      : %s", MANIFEST_CSV)
    logging.info("Failed CSV    : %s", FAILED_CSV)
    logging.info("Log           : %s", LOG_FILE)
    logging.info("=" * 100)

    if failed_rows:
        logging.error('Some cases failed. Check the failure CSV. Exit code=1.')
        return 1

    logging.info('All cases succeeded; exit code=0.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
