"""Feature extraction, model training/comparison and prediction for hand gestures."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import datasets, store

MODEL_PATH = store.DATA / "model.joblib"
METRICS_PATH = store.DATA / "metrics.json"
MIN_PER_CLASS = 10
# 3 = two-hand features using x, y only; models saved with another version must be retrained
FEATURE_VERSION = 3
_cache = {"model": None}

TIPS = [4, 8, 12, 16, 20]
# The trained model uses x and y only: depth (z) from one webcam is a rough estimate, and the
# public dataset (backend/datasets.py) has no z, so 2D features let it be used for training.
HAND_DIM = 42 + 5 + 10       # 21 points x 2, 5 fingertip distances, 10 fingertip pairs
REL_DIM = 3                  # second wrist relative to the first (x, y) + distance
FEATURE_DIM = 2 * HAND_DIM + 2 + REL_DIM


def hand_features(landmarks, mirror=False):
    """21 landmarks -> translation- and scale-invariant 2D feature vector (57 values).
    mirror=True flips a left hand so it looks like a right hand."""
    pts = np.asarray(landmarks, dtype=float).reshape(21, -1)[:, :2]   # accepts [x, y, z] or [x, y]
    pts = pts - pts[0]                       # wrist becomes the origin
    if mirror:
        pts[:, 0] *= -1
    scale = np.linalg.norm(pts[9]) or 1.0    # wrist -> middle-finger base length
    pts = pts / scale
    tip_dist = [np.linalg.norm(pts[t]) for t in TIPS]
    pair = [np.linalg.norm(pts[TIPS[i]] - pts[TIPS[j]])
            for i in range(5) for j in range(i + 1, 5)]
    return np.concatenate([pts.flatten(), tip_dist, pair])


def as_hands(sample):
    """A sample is a list of 1-2 {"side", "landmarks"} hands (older files: one bare 21x3 list)."""
    if sample and isinstance(sample[0], dict):
        return sample
    return [{"side": "Right", "landmarks": sample}]


def features(sample):
    """1 or 2 hands -> fixed-length vector (2 x 57 hand values + 2 presence flags + 3 relative
    position values = 119). One hand: it is mirrored to a right hand, so either hand works.
    Two hands: right hand first, then the left hand mirrored, then where they are relative to each other."""
    hands = as_hands(sample)[:2]
    if len(hands) == 1:
        h = hands[0]
        return np.concatenate([hand_features(h["landmarks"], mirror=h.get("side") == "Left"),
                               np.zeros(HAND_DIM), [1, 0], np.zeros(REL_DIM)])
    a, b = sorted(hands, key=lambda h: (h.get("side") != "Right", h["landmarks"][0][0]))
    pa, pb = (np.asarray(h["landmarks"], dtype=float).reshape(21, 3)[:, :2] for h in (a, b))
    size = (np.linalg.norm(pa[9] - pa[0]) + np.linalg.norm(pb[9] - pb[0])) / 2 or 1.0
    rel = (pb[0] - pa[0]) / size
    return np.concatenate([hand_features(pa), hand_features(pb, mirror=True), [1, 1],
                           rel, [np.linalg.norm(rel)]])


def _candidates():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(),
                                 CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False, cv=3)),
        "MLP Neural Network": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)),
    }


def train(include_public=True):
    """Train on the user's recorded samples, plus the public dataset when include_public is set
    (gestures open_palm, fist, point, ok_sign; fist is the rest position and writes nothing)."""
    own = store.get_samples()
    public = datasets.training_samples() if include_public else {}
    samples = {k: list(v) for k, v in own.items()}
    for label, items in public.items():
        samples.setdefault(label, []).extend(items)
    usable = {k: v for k, v in samples.items() if len(v) >= MIN_PER_CLASS}
    if len(usable) < 2:
        raise ValueError(
            f"Record at least {MIN_PER_CLASS} samples for 2 or more gestures before training"
            + ("" if include_public else ", or include the public dataset") + ".")
    X, y = [], []
    for label, items in usable.items():
        for lm in items:
            X.append(features(lm))
            y.append(label)
    X, y = np.array(X), np.array(y)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results, best_name, best_model, best_acc = [], None, None, -1.0
    for name, model in _candidates().items():
        model.fit(Xtr, ytr)
        acc = accuracy_score(yte, model.predict(Xte))
        results.append({"model": name, "accuracy": round(float(acc), 4)})
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    pred = best_model.predict(Xte)
    labels = sorted(set(y))
    report = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(yte, pred, labels=labels)
    metrics = {
        "best_model": best_name,
        "accuracy": round(float(best_acc), 4),
        "macro_precision": round(report["macro avg"]["precision"], 4),
        "macro_recall": round(report["macro avg"]["recall"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "comparison": results,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "per_class": {l: {k: round(report[l][k], 4) for k in ("precision", "recall", "f1-score")}
                      | {"support": int(report[l]["support"])} for l in labels},
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "samples_per_class": {k: len(v) for k, v in usable.items()},
        "own_samples": {k: len(own.get(k, [])) for k in usable},
        "public_samples": {k: len(public.get(k, [])) for k in usable},
        "title": "Trained model" + (" (your samples + public dataset)" if public else " (your samples)"),
    }
    joblib.dump({"model": best_model, "labels": labels, "version": FEATURE_VERSION}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics))
    _cache["model"] = None
    return metrics


def get_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None


def _load():
    if _cache["model"] is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("No trained model yet. Record samples and train first.")
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("version") != FEATURE_VERSION:
            raise FileNotFoundError("The saved model is from an older version. Click Train model again.")
        _cache["model"] = bundle
    return _cache["model"]


def predict(hands):
    bundle = _load()
    model = bundle["model"]
    proba = model.predict_proba([features(hands)])[0]
    order = np.argsort(proba)[::-1][:3]
    classes = model.classes_
    top = [{"label": str(classes[i]), "confidence": round(float(proba[i]), 4)} for i in order]
    return top[0]["label"], top[0]["confidence"], top
