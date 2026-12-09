"""Public hand-keypoint dataset used for training and for testing the built-in gestures.

Source: kinivi/hand-gesture-recognition-mediapipe (English fork of
Kazuhito00/hand-gesture-recognition-using-mediapipe), file model/keypoint_classifier/keypoint.csv,
Apache License 2.0. 4,787 real MediaPipe hand samples.
Each row: class id, then 21 landmarks as x, y (relative to the wrist, in image pixels, divided by
the largest absolute value). There is no z (depth).
"""
import csv
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import rules

ROOT = Path(__file__).resolve().parent.parent
KINIVI_CSV = ROOT / "datasets" / "raw" / "kinivi_keypoint.csv"

# dataset class id -> GestureDoc label ("fist" has no output: it is the rest position)
KINIVI_LABELS = {0: "open_palm", 1: "fist", 2: "point", 3: "ok_sign"}
KINIVI_NAMES = {0: "Open", 1: "Close", 2: "Pointer", 3: "OK"}
PER_CLASS = 1000          # cap per gesture when training (keeps training fast and balanced)

INFO = {
    "name": "kinivi / Kazuhito00 hand keypoint dataset",
    "source": "https://github.com/kinivi/hand-gesture-recognition-mediapipe",
    "original": "https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe",
    "license": "Apache-2.0",
    "mapping": {KINIVI_NAMES[k]: v for k, v in KINIVI_LABELS.items()},
}
_cache = {}


def _rows():
    if "rows" not in _cache:
        rows = []
        if KINIVI_CSV.exists():
            with open(KINIVI_CSV, newline="", encoding="utf-8-sig") as f:
                for r in csv.reader(f):
                    if len(r) != 43 or int(r[0]) not in KINIVI_LABELS:
                        continue
                    v = [float(x) for x in r[1:]]
                    rows.append((KINIVI_LABELS[int(r[0])], [[v[2 * i], v[2 * i + 1], 0.0] for i in range(21)]))
        _cache["rows"] = rows
    return _cache["rows"]


def available():
    return bool(_rows())


def counts():
    out = {}
    for label, _ in _rows():
        out[label] = out.get(label, 0) + 1
    return out


def info():
    return {**INFO, "available": available(), "samples": len(_rows()), "counts": counts()}


def training_samples(per_class=PER_CLASS, seed=42):
    """{label: [sample, ...]} in GestureDoc's sample format, capped per gesture. The dataset does
    not say which hand was used, so half of the samples (at random) are mirrored left/right.
    Each row is used once, so no sample and its mirror image end up in both training and test."""
    rnd = random.Random(seed)
    by_label = {}
    for label, lm in _rows():
        if rnd.random() < 0.5:
            lm = [[-x, y, z] for x, y, z in lm]
        by_label.setdefault(label, []).append([{"side": "Right", "landmarks": lm}])
    for label, items in by_label.items():
        if len(items) > per_class:
            by_label[label] = rnd.sample(items, per_class)
    return by_label


def evaluate_builtin():
    """Run the built-in (rule-based) recogniser on every dataset sample, with metrics in the same
    shape as training results. Predictions outside the dataset's 4 gestures count as "other"."""
    rows = _rows()
    if not rows:
        raise ValueError("Public dataset not found. Run tools/download_datasets.py first.")
    y_true, y_pred = [], []
    for label, lm in rows:
        pred = rules.classify([{"side": "Right", "landmarks": lm}])["label"]
        y_true.append(label)
        y_pred.append(pred if pred in KINIVI_LABELS.values() else "other")
    labels = [l for l in KINIVI_LABELS.values()]
    cm_labels = labels + (["other"] if "other" in y_pred else [])
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels)
    return {
        "title": "Built-in gestures tested on the public dataset (no training)",
        "best_model": "Built-in rules",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(report["macro avg"]["precision"], 4),
        "macro_recall": round(report["macro avg"]["recall"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "comparison": [],
        "labels": labels,
        "cm_labels": cm_labels,
        "confusion_matrix": cm[:len(labels)].tolist(),
        "per_class": {l: {k: round(report[l][k], 4) for k in ("precision", "recall", "f1-score")}
                      | {"support": int(report[l]["support"])} for l in labels},
        "n_train": 0,
        "n_test": len(rows),
        "note": "The dataset has no depth (z), so this is a harder test than live camera use.",
    }
