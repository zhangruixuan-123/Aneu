
import base64
import io
import json
import math
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from PIL import Image

from dashboard import load_volume, frame_image
from roi_export_worker import ordinary_directory, ordinary_file


REGIONS = {"MaxROI", "PeriWholeROI-3", "PeriMaxROI-3"}
MAX_ROI_COLOR = (241, 80, 91, 120)
PERI_ROI_COLOR = (164, 37, 37, 120)  
PERI_EXPANSION_COLOR = (87, 214, 87, 120)  


def encode_png(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def to_data(volume, mask, index, dimensions):
    return encode_png(frame_image(volume, mask, index, dimensions))


def native_frame_data(volume, mask, index):
    return to_data(volume, mask, index, volume[0].shape[:2])


def load_region(region, image_path, label_path, source):
    if region not in REGIONS:
        raise ValueError("Unknown ROI preview type.")
    for file in (image_path, label_path):
        ordinary_directory(file.parent.parent.parent)
        ordinary_directory(file.parent.parent)
        ordinary_directory(file.parent)
        ordinary_file(file)
    header = nib.load(str(image_path))
    label = nib.load(str(label_path))
    if len(header.shape) != 3 or header.shape != label.shape or math.prod(header.shape) > 80_000_000:
        raise ValueError("ROI image and label dimensions do not match or exceed the preview limit.")
    if not np.allclose(header.affine, label.affine, rtol=0, atol=1e-3):
        raise ValueError("ROI image and label spatial metadata do not match.")
    if region == "PeriWholeROI-3":
        if header.shape != source[0].shape or not np.allclose(header.affine, source[1], rtol=0, atol=1e-3):
            raise ValueError("PeriWholeROI-3 does not match the active DSA image.")
        image = source
    else:
        if header.shape[2] != 1:
            raise ValueError("MaxROI previews require a single-frame image.")
        image = (header.get_fdata(dtype=np.float32, caching="unchanged"), header.affine, *source[2:])
    values = np.asanyarray(label.dataobj)
    if not np.isin(values, (0, 1) if region == "MaxROI" else (0, 1, 2)).all():
        raise ValueError("The labels contain unsupported pixel values.")
    values = values.astype(np.uint8, copy=False)
    if region != "PeriWholeROI-3":
        source_axes = nib.orientations.io_orientation(source[1])
        stored_axes = nib.orientations.io_orientation(header.affine)
        flips = tuple(axis for axis in (0, 1)
                      if source_axes[axis, 0] == stored_axes[axis, 0]
                      and source_axes[axis, 1] == -stored_axes[axis, 1])
        if flips:
            image = (np.flip(image[0], axis=flips), *image[1:])
            values = np.flip(values, axis=flips)
    return image, values


def region_frame(image, labels, index, *, peri=False):
    i = min(max(0, int(index)), labels.shape[2] - 1)
    frame = labels[:, :, i].T

    def mask_layer(value, rgba):
        palette = np.array([(0, 0, 0, 0), rgba], dtype=np.uint8)
        pixels = Image.fromarray(palette[(frame == value).astype(np.uint8)])
        return encode_png(pixels)

    result = {
        "image": native_frame_data(image, None, i),
        "overlay": mask_layer(1, PERI_ROI_COLOR if peri else MAX_ROI_COLOR),
    }
    if peri:
        result["expansion"] = mask_layer(2, PERI_EXPANSION_COLOR)
    return result


def protocol():
    volume = mask = None
    regions = {}
    for line in sys.stdin:
        try:
            request = json.loads(line)
            op = request["op"]
            if op == "dsa":
                volume = load_volume(Path(request["path"]))
                mask = None
                regions.clear()
                reply = dict(frames=int(volume[0].shape[2]), thumbAspect=volume[0].shape[0] / volume[0].shape[1], mask=False)
            elif op == "mask" and volume is not None:
                mask = load_volume(Path(request["path"]), volume)
                reply = dict(frames=int(volume[0].shape[2]), thumbAspect=volume[0].shape[0] / volume[0].shape[1], mask=True)
            elif op == "region" and volume is not None and mask is not None:
                region = request["region"]
                key = region, request["imagePath"], request["labelPath"]
                if key not in regions:
                    regions[key] = load_region(region, Path(key[1]), Path(key[2]), volume)
                reply = region_frame(*regions[key], request["index"], peri=region != "MaxROI")
            elif op == "thumbnails" and volume is not None:
                n = volume[0].shape[2]
                visible = mask if request.get("overlay") is True else None
                reply = [{"index": j, "image": to_data(volume, visible, j, (138, 170))}
                         for j in request["indices"] if 0 <= j < n]
            elif op == "frames" and volume is not None:
                n = volume[0].shape[2]
                i = min(max(0, int(request["index"])), n - 1)
                visible = mask if request.get("overlay") is True else None
                reply = {
                    "index": i,
                    "main": native_frame_data(volume, visible, i),
                }
            else:
                raise ValueError("Load a DSA projection sequence first.")
            response = {"ok": True, "data": reply}
        except Exception as ex:
            response = {"ok": False, "error": str(ex)}
        print(json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    protocol()
