
import bisect
import csv
import json
import math
from pathlib import Path
import hashlib
import sys
import warnings

ROOT = Path(__file__).resolve().parent
from defaults import COIL, STENT



def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_features(path, names):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("The CSV contains duplicate column names.")
        missing = set(["ID", *names]) - set(fields)
        if missing:
            raise ValueError("Missing columns: " + "; ".join(sorted(missing)[:8]))
        output = {}
        for line, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"CSV row {line} has an incorrect column count.")
            case = (row.get("ID") or "").strip()
            if not case or case in output:
                raise ValueError(f"CSV row {line} has a missing or duplicate ID.")
            try:
                values = [float(row[name]) for name in names]
            except (ValueError, TypeError):
                raise ValueError(f"CSV row {line} contains nonnumeric or missing feature values.") from None
            if not all(map(math.isfinite, values)):
                raise ValueError(f"CSV row {line} contains nonfinite feature values.")
            output[case] = values
    if not output:
        raise ValueError("The CSV contains no data rows.")
    return output


def map_ltp(value, specs, tau):
    if not math.isfinite(value):
        raise ValueError("The diameter model returned a nonfinite value.")
    upper = bisect.bisect_right(specs, value)
    if upper == 0:
        return specs[0]
    if upper == len(specs):
        return specs[-1]
    a, b = specs[upper - 1 : upper + 1]
    return b if value > a + tau * (b - a) else a


def validated_names(meta, count):
    names = meta["feature_names"]
    if not isinstance(names, list) or len(names) != count or any(not isinstance(n, str) or not n or n == "ID" for n in names) or len(set(names)) != count:
        raise ValueError("The model feature list does not match.")
    return names


def verified_model(path, digest):
    import io
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("The model file is too large or is not the expected frozen model.")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Model verification failed. Select the original frozen model folder or a complete copy.")
    return io.BytesIO(blob)


def predict(stent_csv, coil_csv, stent_dir=STENT, coil_dir=COIL):
    import joblib
    import numpy as np
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning

    sm = read_json(stent_dir / "training_metadata.json")
    cm = read_json(coil_dir / "final_model_metadata.json")
    sn, cn = validated_names(sm, 83), validated_names(cm, 10)
    if sklearn.__version__ != sm["sklearn_version"]:
        raise RuntimeError(f"The model requires scikit-learn {sm['sklearn_version']}; the installed version is {sklearn.__version__}.")
    s, c = read_features(stent_csv, sn), read_features(coil_csv, cn)
    if s.keys() != c.keys():
        raise ValueError("The feature tables contain different sets of IDs. Prediction was not run.")
    with (coil_dir / "Train_fixed_coil_specification_mapping.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    specs = [float(row["coil_diameter_mm"]) for row in rows]
    tau = float(cm["selected_LTP_tau"])
    if (len(specs) != 23 or specs != sorted(set(specs)) or any(not math.isfinite(x) or x <= 0 for x in specs)
            or [int(row["spec_rank"]) for row in rows] != list(range(len(specs)))
            or specs != cm["Train_fixed_specification_catalog_mm"] or not 0 <= tau <= 1):
        raise ValueError("The LTP specifications or parameters do not match the frozen model metadata.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(verified_model(stent_dir / "final_model.joblib", "4c71768ebd5f9ccf2db25665a19d03ef4410836ad3df1d7fd29d6858d6f3c695"))
        coil = joblib.load(verified_model(coil_dir / "final_regression_model.joblib", "b27c3df7383aa759ac7cbf688457a92a90eebfd883adeac98da8d2857667e087"))
    stent = bundle["estimator"]
    if (list(bundle["feature_names"]) != sn or stent.n_features_in_ != len(sn)
            or list(stent.classes_) != [0, 1] or coil.n_features_in_ != len(cn) or coil.kernel != "rbf"):
        raise ValueError("The model does not match the frozen feature list.")
    sx, cx = np.array(list(s.values())), np.array([c[k] for k in s])
    labels, scores, raw = stent.predict(sx), stent.decision_function(sx), coil.predict(cx)
    result = []
    for label, score, dia in zip(labels, scores, raw):
        if label not in (0, 1) or not math.isfinite(float(score)):
            raise ValueError("The stent model returned an invalid output.")
        result.append((int(label), float(score), float(dia), map_ltp(float(dia), specs, tau)))
    return result


def run_protocol():
    try:
        request = json.load(sys.stdin)
        keys = ("stent_csv", "coil_csv", "stent_dir", "coil_dir")
        if set(request) != set(keys) or any(not isinstance(request[k], str) or not request[k].strip() for k in keys):
            raise ValueError("Missing required request inputs.")
        result = predict(*(Path(request[k]) for k in keys))
        response = {"ok": True, "rows": result}
    except Exception as exc:
        response = {"ok": False, "error": str(exc)}
    print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    run_protocol()
