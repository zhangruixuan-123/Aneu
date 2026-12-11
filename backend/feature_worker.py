
import contextlib
import json
import logging
from pathlib import Path
import sys

def run():
    try:
        request = json.load(sys.stdin)
        expected = {"image_path", "mask_path", "stent_dir", "coil_dir"}
        if set(request) != expected or any(not isinstance(request[k], str) or not request[k].strip() for k in expected):
            raise ValueError("Missing required image prediction inputs.")
        image, mask, stent, coil = (Path(request[k]) for k in ("image_path", "mask_path", "stent_dir", "coil_dir"))
        if image.name.casefold() != mask.name.casefold() or not image.name.lower().endswith(".nii.gz"):
            raise ValueError("The DSA image and ROI must be .nii.gz files with matching names.")
        logging.disable(logging.CRITICAL)
        output = sys.stdout
        def progress(stage):
            print(json.dumps({"stage": stage}, ensure_ascii=True), file=output, flush=True)

        progress("Prepare ROI")
        with contextlib.redirect_stdout(sys.stderr):
            from feature_pipeline import from_images
            rows, index = from_images(image, mask, stent, coil, progress=progress)
        response = {"ok": True, "rows": rows, "maxFrame": index + 1}
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    print(json.dumps(response, ensure_ascii=True, allow_nan=False), flush=True)

if __name__ == "__main__":
    run()
