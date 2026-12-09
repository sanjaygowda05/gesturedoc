"""Moving (dynamic) gestures: drawing a circle in the air with the index finger.

Idea and data from Kazuhito00/hand-gesture-recognition-using-mediapipe ("point history" classifier),
English fork kinivi/hand-gesture-recognition-mediapipe, Apache License 2.0:
datasets/raw/kinivi_point_history.csv, 5,296 real index-fingertip paths of 16 positions each,
classes Stop, Clockwise, Counter Clockwise, Move.

Each path: 16 (x, y) fingertip positions relative to the first one, divided by the image width
and height. Their camera was 960 x 540 and the image was mirrored (selfie view), which is also what
the user sees on screen in GestureDoc, so "clockwise" means clockwise as the user sees it.
"""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from . import store

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "datasets" / "raw" / "kinivi_point_history.csv"
MODEL_PATH = store.DATA / "motion_model.joblib"
METRICS_PATH = store.DATA / "motion_metrics.json"
LENGTH = 16                                   # fingertip positions per path
SAMPLE_MS = 40                                # the page records one position every 40 ms
CLASSES = {0: "stop", 1: "circle_clockwise", 2: "circle_counterclockwise", 3: "move"}
DATASET_ASPECT = 540 / 960                    # their camera height / width
VERSION = 1
_cache = {}


def _features(path):
    """16 x (x, y) relative path -> raw positions + shape features that describe a circle:
    signed area (turning direction), path length, net movement and total turning angle."""
    p = np.asarray(path, dtype=float).reshape(LENGTH, 2)
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))   # > 0 = clockwise on screen (y down)
    steps = np.diff(p, axis=0)
    length = float(np.linalg.norm(steps, axis=1).sum())
    net = float(np.linalg.norm(p[-1] - p[0]))
    ang = np.arctan2(steps[:, 1], steps[:, 0])
    turn = np.diff(ang)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi                     # wrap to [-pi, pi]
    moving = np.linalg.norm(steps, axis=1)[1:] > 1e-3
    turning = float(turn[moving].sum()) if moving.any() else 0.0
    scale = length or 1.0
    return np.concatenate([p.flatten(), [area, area / (scale * scale), length, net, net / scale, turning]])


def _rows():
    if "rows" not in _cache:
        rows = []
        if CSV.exists():
            with open(CSV, newline="", encoding="utf-8-sig") as f:
                for r in csv.reader(f):
                    if len(r) == 1 + 2 * LENGTH and int(r[0]) in CLASSES:
                        v = [float(x) for x in r[1:]]
                        rows.append((CLASSES[int(r[0])], [v[2 * i:2 * i + 2] for i in range(LENGTH)]))
        _cache["rows"] = rows
    return _cache["rows"]


def available():
    return bool(_rows())


def counts():
    out = {}
    for label, _ in _rows():
        out[label] = out.get(label, 0) + 1
    return out


def train():
    rows = _rows()
    if not rows:
        raise ValueError("Motion dataset not found. Run tools/download_datasets.py first.")
    X = np.array([_features(p) for _, p in rows])
    y = np.array([l for l, _ in rows])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, ytr)
    pred = model.predict(Xte)
    labels = list(CLASSES.values())
    report = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {
        "title": "Moving gestures (finger circles), trained on the public point-history dataset",
        "best_model": "Random Forest",
        "accuracy": round(float(accuracy_score(yte, pred)), 4),
        "macro_precision": round(report["macro avg"]["precision"], 4),
        "macro_recall": round(report["macro avg"]["recall"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "comparison": [],
        "labels": labels,
        "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
        "per_class": {l: {k: round(report[l][k], 4) for k in ("precision", "recall", "f1-score")}
                      | {"support": int(report[l]["support"])} for l in labels},
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "note": "Each sample is 16 index-fingertip positions (about 0.6 s). stop = finger still, "
                "move = any other movement.",
    }
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X, y)  # final: all data
    joblib.dump({"model": model, "version": VERSION}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics))
    _cache.pop("model", None)
    return metrics


def get_metrics():
    if not METRICS_PATH.exists():
        train()
    return json.loads(METRICS_PATH.read_text())


def _model():
    if "model" not in _cache:
        bundle = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
        if not bundle or bundle.get("version") != VERSION:
            train()
            bundle = joblib.load(MODEL_PATH)
        _cache["model"] = bundle["model"]
    return _cache["model"]


def to_dataset_units(trail, aspect):
    """Page trail -> the dataset's units. trail: 16 [x, y] fingertip positions as MediaPipe gives
    them (0..1 of the camera image, not mirrored); aspect: image height / width."""
    p = np.asarray(trail, dtype=float).reshape(LENGTH, 2)
    rel = p - p[0]
    rel[:, 0] = -rel[:, 0]                       # mirror, like the selfie view the user sees
    rel[:, 1] = rel[:, 1] * aspect / DATASET_ASPECT   # same physical size in their 16:9 frame
    return rel


def classify(trail, aspect=0.75):
    model = _model()
    proba = model.predict_proba([_features(to_dataset_units(trail, aspect))])[0]
    order = np.argsort(proba)[::-1][:3]
    top = [{"label": str(model.classes_[i]), "confidence": round(float(proba[i]), 4)} for i in order]
    return top[0]["label"], top[0]["confidence"], top
