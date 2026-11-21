"""Stage Two on 2024 with Platt scaling, for reference when the pipeline chose not to use it.

    .venv/bin/python scripts/platt_reference.py [--dataset real]

The pipeline applies Platt scaling only if it lowers the calibration error on 2023. When it does not, the
final report still shows what Platt scaling would have given. This fits the same calibrator on 2023 to the
saved Stage Two model and scores 2024. It reports only: it changes no model, setting or choice.
Writes artifacts/<ds>/reports/stage2_platt_reference.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.frozen import FrozenEstimator  # noqa: E402

from screensmart import dataset  # noqa: E402
from screensmart.config import Paths  # noqa: E402
from screensmart.evaluate import classification_metrics  # noqa: E402
from screensmart.pipeline import BUNDLE  # noqa: E402
from screensmart.stage2 import CLASSES, stage2_matrix  # noqa: E402
from screensmart.utils import write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="real")
    paths = Paths(ap.parse_args().dataset)
    split = dataset.load_split(paths)
    b = joblib.load(paths.models / BUNDLE)
    s1, s2 = b["stage1"], b["stage2"]
    model = s2.models[s2.best]

    def matrix(d):
        X1 = s1.transformer.transform(d, d["distributor_tier"])
        return stage2_matrix(X1, s1.predict_point(X1))[s2.columns]

    enc = {c: i for i, c in enumerate(CLASSES)}
    Xva, Xte = matrix(split.val), matrix(split.test)
    yva = split.val["tier"].map(enc).to_numpy()
    y_test = split.test["tier"].to_numpy()
    platt = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(Xva, yva)
    raw = classification_metrics(y_test, model.predict_proba(Xte), CLASSES)
    cal = classification_metrics(y_test, platt.predict_proba(Xte), CLASSES)
    out = {"model": s2.best, "used_by_pipeline": s2.test_metrics.get("calibration"),
           "without_platt": {k: raw[k] for k in ("accuracy", "macro_F1", "ECE")},
           "with_platt": {k: cal[k] for k in ("accuracy", "macro_F1", "ECE")}}
    assert np.isclose(raw["accuracy"], s2.test_metrics_uncalibrated["accuracy"]), "does not match the saved run"
    write_json(out, paths.reports / "stage2_platt_reference.json")
    print(out)


if __name__ == "__main__":
    main()
