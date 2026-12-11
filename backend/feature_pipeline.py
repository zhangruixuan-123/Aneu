
import csv
import importlib.util
import hashlib
import math
from pathlib import Path
import sys
import tempfile
from functools import lru_cache

from defaults import SOURCE, STENT, COIL
from backend import read_json, validated_names, predict
from selected_radiomics import execute_selected

BASE = SOURCE / "Data/Max_ROI_2D_CUT"
SCRIPTS = BASE / "2D_CUT"
TRAIN = SCRIPTS / "Interal/Train/Origin"
STATS = {
    "whole": BASE / "Whole_Rebuild/Interal_Train_Origin_3D_rad_features_Z-score/mean_std/mean_std_Interal_Train_Origin_3D_rad_features.csv",
    "max": TRAIN / "Data/Train/Z-score/mean_std/mean_std_2D_radiomics.csv",
    "micd": TRAIN / "Data/Train/Z-score/mean_std/mean_std_2D_computer_value.csv",
    "peri2": TRAIN / "2D_padding/Radiomics_Data/Train_Z-score/mean_std/mean_std_padding_3_2D_radiomics.csv",
    "peri3": TRAIN / "3D_padding/Radiomics_Data/Train_Z-score/mean_std/mean_std_padding_3_3D_radiomics.csv",
}
LEGACY = {
    "slice": "extract_max_roi_2d_Qianzhan_Interal_Pre.py",
    "pad": "generate_all_peritumor_padding_1_2_3_4_5.py",
    "whole": "extract_1834_radiomics_Interal_Test_Pre_3D_Final.py",
    "max": "extract_953_radiomics_Interal_Test_Pre_Final.py",
    "peri": "extract_merge_all_datasets_peritumor_2D_3D_radiomics.py",
    "micd": "calculate_2D_MICD_FeretMin_FeretMax_Interal_Test_Pre_Final.py",
}


@lru_cache(maxsize=1)
def source_manifest():
    return read_json(Path(__file__).with_name("feature_sources.json"))


def verify_source(file, group, key):
    expected = source_manifest()[group][key]
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError("The original training file differs from the verified version: " + key)


@lru_cache(maxsize=None)
def original(key):
    path = SCRIPTS / LEGACY[key]
    verify_source(path, "scripts", key)
    name = "_aneu_legacy_" + key
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the original feature extraction module: " + key)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=None)
def training_stats(family):
    verify_source(STATS[family], "stats", family)
    stats = {}
    with STATS[family].open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            k = row["feature"].strip()
            m, sd = float(row["mean_train"]), float(row["std_train_ddof0"])
            if k in stats or not math.isfinite(m) or not math.isfinite(sd) or sd < 0:
                raise ValueError("Invalid training statistics: " + family)
            stats[k] = (m, sd)
    if not stats:
        raise ValueError("Training statistics are empty: " + family)
    return stats


def feature_family(name):
    for prefix, family in (("3D_padding_", "peri3"), ("2D_padding_", "peri2"), ("3D_", "whole"), ("2D_", "max")):
        if name.startswith(prefix):
            return family, name[len(prefix):]
    if name == "Maximum_Inscribed_Circle_Diameter":
        return "micd", name
    raise ValueError("No verified source for model feature: " + name)


def standardized(raw, names):
    result = {}
    for name in names:
        family, source = feature_family(name)
        value = float(raw[family][source])
        mean, sd = training_stats(family)[source]
        if not math.isfinite(value):
            raise ValueError("Invalid feature value: " + name)
        z = (value-mean)/sd if sd > (1e-15 if family in ('max', 'micd') else 1e-12) else 0.0
        if not math.isfinite(z):
            raise ValueError("Invalid standardized feature value: " + name)
        result[name] = z
    return result


def selected_requirements(*model_names):
    needed = {name: set() for name in STATS}
    for names in model_names:
        for name in names:
            family, source = feature_family(name)
            needed[family].add(source)
    return needed


def prepare_regions(image_path, mask_path, temp):
    import nibabel as nib
    import numpy as np
    img, roi = nib.load(str(image_path)), nib.load(str(mask_path))
    if len(img.shape) != 3 or img.shape != roi.shape or not np.allclose(img.affine, roi.affine, atol=1e-3, rtol=0):
        raise ValueError("Image and ROI dimensions or spatial metadata do not match.")
    if img.shape[2] < 2 or img.shape[2] >= min(img.shape[:2]):
        raise ValueError("Only 3D rotational DSA stacks with projection frames on the third axis are supported.")
    if math.prod(img.shape) > 80_000_000:
        raise ValueError("The projection sequence exceeds the size limit for this research build.")
    slice_mod, pad_mod = original("slice"), original("pad")
    labels = np.asanyarray(roi.dataobj)
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("WholeROI must be a binary 0/1 mask, not a grayscale DSA image.")
    original_mask = slice_mod.get_binary_roi(labels)
    idx, _, _, _ = slice_mod.find_max_roi_slice(original_mask, 2)
    image_2d = slice_mod.extract_singleton_slice(img, 2, idx)
    label_slice = slice_mod.extract_singleton_slice(roi, 2, idx)
    image_2d = nib.as_closest_canonical(image_2d)
    label_2d = nib.as_closest_canonical(slice_mod.make_label_output_image(label_slice))
    img2, roi2, peri2, peri3 = (temp / f"{k}.nii.gz" for k in ("image2", "roi2", "peri2", "peri3"))
    nib.save(image_2d, img2); nib.save(label_2d, roi2)
    for mask_img, binary, dest in [(label_2d, np.asanyarray(label_2d.dataobj) > 0, peri2), (roi, original_mask, peri3)]:
        grown = binary
        for _ in range(3):
            grown = pad_mod.one_step_inplane_dilation(grown)
        nib.save(pad_mod.make_output_nifti(mask_img, pad_mod.encode_padding(binary, grown)), dest)

    return idx, img2, roi2, peri2, peri3


def extract_raw(image_path, mask_path, temp, needed, progress=lambda _: None):
    idx, img2, roi2, peri2, peri3 = prepare_regions(image_path, mask_path, temp)
    progress("WholeROI")
    wmod = original("whole")
    wi, wm, _ = wmod.load_and_prepare_case(Path(image_path), Path(mask_path))
    whole = execute_selected(wmod.EXTRACTOR, wi, wm, wmod.LABEL_VALUE, needed["whole"])
    progress("MaxROI")
    xmod = original("max")
    xi, xm, dim, _ = xmod.load_and_prepare_case(img2, roi2)
    max_names = needed["max"]
    shape_names = set(xmod.SHAPE2D_OUTPUT_NAMES)
    maxroi = execute_selected(xmod.get_main_extractor(dim), xi, xm, xmod.LABEL_VALUE, max_names - shape_names)
    maxroi.update(execute_selected(xmod.get_shape2d_extractor(dim), xi, xm, xmod.LABEL_VALUE,
                                      max_names & shape_names, shape_names))
    pmod = original("peri")
    progress("PeriWholeROI-3")
    pi, pm, _ = pmod.load_and_validate_3d_case(Path(image_path), peri3)
    periwhole = execute_selected(pmod.build_3d_extractor(), pi, pm, pmod.TARGET_LABEL_3D, needed["peri3"])
    progress("PeriMaxROI-3")
    si, sm, props = pmod.load_and_prepare_2d_case(img2, peri2)
    dim = int(props["force2Ddimension"])
    peri_names = needed["peri2"]
    shape_names = set(pmod.SHAPE2D_OUTPUT_NAMES)
    perimax = execute_selected(pmod.get_main_2d_extractor(dim), si, sm, pmod.LABEL_VALUE_FOR_2D_EXTRACTOR,
                               peri_names - shape_names)
    perimax.update(execute_selected(pmod.get_shape2d_extractor(dim), si, sm, pmod.LABEL_VALUE_FOR_2D_EXTRACTOR,
                                    peri_names & shape_names, shape_names))
    progress("MICD")
    mmod = original("micd")
    mmask, _ = mmod.read_case_mask(img2, roi2)
    micd = mmod.maximum_inscribed_circle_diameter(mmask)
    return {"whole":whole, "max":maxroi, "peri3":periwhole, "peri2":perimax,
            "micd":{"Maximum_Inscribed_Circle_Diameter": micd}}, idx


def from_images(image, mask, stent_dir=STENT, coil_dir=COIL, progress=lambda _: None):
    stent_names = validated_names(read_json(stent_dir / "training_metadata.json"), 83)
    coil_names = validated_names(read_json(coil_dir / "final_model_metadata.json"), 10)
    with tempfile.TemporaryDirectory(prefix="aneu-features-") as scratch:
        temp = Path(scratch)
        raw, index = extract_raw(image, mask, temp, selected_requirements(stent_names, coil_names), progress)
        progress("Z-score")
        stent_features, coil_features = standardized(raw, stent_names), standardized(raw, coil_names)
        for filename, values in (("stent.csv", stent_features), ("coil.csv", coil_features)):
            with (temp / filename).open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["ID", *values])
                writer.writeheader()
                writer.writerow({"ID":"local-case", **values})
        progress("Predict")
        return predict(temp / "stent.csv", temp / "coil.csv", stent_dir, coil_dir), index
