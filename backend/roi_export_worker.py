
import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

SCHEMA = "aneudsapilot-case-roi-v1"
REGIONS = ("WholeROI", "MaxROI", "PeriWholeROI-3", "PeriMaxROI-3")


def fingerprint(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def ordinary_directory(path):
    info = path.lstat()
    flags = getattr(info, "st_file_attributes", 0)
    if not stat.S_ISDIR(info.st_mode) or flags & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError("The case folder contains a link or redirection. No files were written.")


def ordinary_file(path):
    info = path.lstat()
    flags = getattr(info, "st_file_attributes", 0)
    if not stat.S_ISREG(info.st_mode) or flags & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError("The existing output is not a regular file. It was not overwritten.")


def locations(image_name):
    return [Path(region) / part / image_name for region in REGIONS for part in ("image","label")]


def read_existing(target, name, sources):
    ordinary_directory(target)
    meta = target / "manifest.json"
    ordinary_file(meta)
    if meta.stat().st_size > 65536:
        raise ValueError("The existing case manifest is invalid. Existing files were not overwritten.")
    memo = json.loads(meta.read_text(encoding="utf-8"))
    if memo.get("schema") != SCHEMA or memo.get("source_sha256") != sources:
        raise ValueError("A case with the same name has different source data. It was not overwritten.")
    files = memo["files"]
    if set(files) != {rel.as_posix() for rel in locations(name)}:
        raise ValueError("The case manifest is incomplete. Existing files were not overwritten.")
    for rel in locations(name):
        ordinary_directory(target / rel.parent.parent)
        ordinary_directory(target / rel.parent)
        p = target / rel
        ordinary_file(p)
        if fingerprint(p) != files[rel.as_posix()]:
            raise ValueError("Files in the existing case have changed. They were not overwritten.")
    frame = memo.get("max_frame_1_based")
    if not isinstance(frame,int) or frame < 1:
        raise ValueError("The existing case has an invalid MaxROI frame number.")
    return frame


def save_case(img, roi, dest):
    from feature_pipeline import prepare_regions
    if img.name.casefold() != roi.name.casefold() or not img.name.lower().endswith(".nii.gz"):
        raise ValueError("The DSA and precomputed ROI must be .nii.gz files with matching names.")
    case = img.name[:-7]
    if not case or case in (".","..") or case.endswith((" ",".")):
        raise ValueError("The case filename cannot be used as a folder name.")
    sources = {"image": fingerprint(img), "label": fingerprint(roi)}
    dest.mkdir(parents=True,exist_ok=True)
    ordinary_directory(dest)
    target = dest / case
    if os.path.lexists(target):
        try:
            frame = read_existing(target,img.name,sources)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError("The existing case folder could not be verified against the current inputs. It was not overwritten.") from exc
        reused = True
    else:
        with tempfile.TemporaryDirectory(prefix=".aneu-case-",dir=dest) as scratch:
            work = Path(scratch)
            idx, img2, roi2, peri2, peri3 = prepare_regions(img,roi,work)
            staging = work / "complete"
            pairs = ((img,roi),(img2,roi2),(img,peri3),(img2,peri2))
            files = {}
            for region, pair in zip(REGIONS,pairs):
                for part, source in zip(("image","label"),pair):
                    rel = Path(region) / part / img.name
                    path = staging / rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source,path)
                    files[rel.as_posix()] = fingerprint(path)
            if files[f"WholeROI/image/{img.name}"] != sources["image"] or files[f"WholeROI/label/{img.name}"] != sources["label"]:
                raise ValueError("The source image or ROI changed during saving. The save was canceled.")
            frame = idx + 1
            (staging/"manifest.json").write_text(json.dumps({"schema":SCHEMA,"source_sha256":sources,"files":files,
                "max_frame_1_based":frame,"peri_in_plane_px":3,
                "labels":{"0":"background","1":"original ROI","2":"added rim"}},
                indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
            if os.path.lexists(target):
                raise ValueError("Another window is saving this case. Existing files were not overwritten.")
            staging.rename(target)
        reused = False
    return {"outputFolder":str(target),"maxFrame":frame,"reused":reused,
            "imagePath":str(target/"WholeROI"/"image"/img.name),
            "maskPath":str(target/"WholeROI"/"label"/img.name)}


def run():
    try:
        request = json.load(sys.stdin)
        if set(request) != {"image_path","mask_path","output_dir"}:
            raise ValueError("Missing required case export inputs.")
        img, roi, dest = (Path(request[k]) for k in ("image_path","mask_path","output_dir"))
        logging.disable(logging.CRITICAL)
        with contextlib.redirect_stdout(sys.stderr):
            result = save_case(img,roi,dest)
        response = {"ok":True,**result}
    except Exception as e:
        response = {"ok":False,"error":str(e)}
    print(json.dumps(response,ensure_ascii=True),flush=True)

if __name__ == "__main__":
    run()
