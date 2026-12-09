"""Built-in gestures that work without any training (rule-based, from finger joint angles).

Each finger gets a score from 0 (curled) to 1 (extended). A gesture is a pattern of those
scores, and its confidence is the geometric mean of how well each finger matches the pattern.

One hand  -> word gestures   (open_palm, thumbs_up, peace, ...)
Two hands -> command gestures (both_palms, both_thumbs_up, ...): both hands show the same shape.
"""
import numpy as np

# index..pinky as (knuckle, middle joint, top joint, tip) landmark indices
FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

# 1 = extended, 0 = curled, None = either (thumb is hard to see in some shapes)
SINGLE = {
    "open_palm": (None, 1, 1, 1, 1),
    "fist": (0, 0, 0, 0, 0),
    "point": (None, 1, 0, 0, 0),
    "peace": (None, 1, 1, 0, 0),
    "three": (None, 1, 1, 1, 0),
    "call_me": (1, 0, 0, 0, 1),
    "i_love_you": (1, 1, 0, 0, 1),
    "thumbs_up": (1, 0, 0, 0, 0),
    "thumbs_down": (1, 0, 0, 0, 0),
}

# two-hand commands: both hands show the same single-hand shape
BOTH = {
    "open_palm": "both_palms",
    "fist": "both_fists",
    "point": "both_point",
    "peace": "both_peace",
    "thumbs_up": "both_thumbs_up",
    "thumbs_down": "both_thumbs_down",
}

# Thresholds, in units of palm size (wrist to middle-finger knuckle). Tune here if needed.
# Checked against MediaPipe landmarks from real hand photos: straight fingers bend 1-38 deg,
# curled 84-177 deg; an extended thumb's tip is 0.34-1.04 further from the pinky knuckle than
# its base, a tucked thumb at most 0.21; thumbs up/down put the tip 0.54+ beyond every knuckle.
FINGER_BEND_DEG = 60     # bend above this at the middle joint = curled
THUMB_AWAY = 0.20        # main thumb test (see above)
THUMB_REACH = 0.45       # thumb tip at least this far from the index knuckle
THUMB_VERTICAL = 0.35    # thumb tip this far above (or below) all knuckles = thumbs up (down)
OK_TOUCH = 0.30          # thumb tip and index tip closer than this = "OK" circle


def _sig(x):
    return float(1.0 / (1.0 + np.exp(-x)))


def _bend(a, b, c):
    """Angle in degrees between a->b and b->c (0 = straight line)."""
    v1, v2 = b - a, c - b
    cos = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _points(landmarks):
    p = np.asarray(landmarks, dtype=float).reshape(21, 3)
    palm = float(np.linalg.norm(p[9] - p[0])) or 1.0
    return p, palm


def finger_scores(landmarks):
    """[thumb, index, middle, ring, pinky] extension scores between 0 and 1."""
    p, palm = _points(landmarks)
    d = lambda i, j: float(np.linalg.norm(p[i] - p[j]))
    reach = d(4, 5) / palm                      # thumb tip away from index knuckle
    away = (d(4, 17) - d(2, 17)) / palm         # thumb tip further from pinky side than its base
    thumb = _sig((away - THUMB_AWAY) / 0.05) * _sig((reach - THUMB_REACH) / 0.06) \
        * _sig((60 - _bend(p[2], p[3], p[4])) / 10)
    scores = [thumb]
    for mcp, pip, _dip, tip in FINGERS:
        bend = _bend(p[mcp], p[pip], p[tip])
        far = (d(tip, 0) - d(pip, 0)) / palm    # tip further from the wrist than the middle joint
        scores.append(_sig((FINGER_BEND_DEG - bend) / 10) * _sig(far / 0.05))
    return scores


def _match(scores, pattern):
    parts = [s if want else 1.0 - s for s, want in zip(scores, pattern) if want is not None]
    return float(np.prod(parts) ** (1.0 / len(parts)))


def classify_hand(landmarks):
    """Scores for every single-hand gesture: {name: confidence}."""
    p, palm = _points(landmarks)
    s = finger_scores(landmarks)
    out = {name: _match(s, pat) for name, pat in SINGLE.items()}
    # thumbs up / down: thumb tip above / below every knuckle (image y grows downwards)
    knuckles_y = p[[5, 9, 13, 17], 1]
    above = float(knuckles_y.min() - p[4, 1]) / palm
    below = float(p[4, 1] - knuckles_y.max()) / palm
    out["thumbs_up"] *= _sig((above - THUMB_VERTICAL) / 0.08)
    out["thumbs_down"] *= _sig((below - THUMB_VERTICAL) / 0.08)
    # OK sign: thumb and index tips touch, other three fingers up
    touch = float(np.linalg.norm(p[4] - p[8])) / palm
    out["ok_sign"] = _sig((OK_TOUCH - touch) / 0.06) * _match(s, (None, None, 1, 1, 1))
    return out, s


def _ranked(scores):
    top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return [{"label": k, "confidence": round(v, 4)} for k, v in top]


def classify(hands):
    """hands: list of 1-2 {"side", "landmarks"} -> label, confidence, top-3 and finger scores."""
    per_hand = [classify_hand(h["landmarks"]) for h in hands[:2]]
    fingers = [{"side": h.get("side", "Right"), "scores": [round(x, 2) for x in s]}
               for h, (_, s) in zip(hands, per_hand)]
    if len(per_hand) == 1:
        scores = per_hand[0][0]
    else:
        a, b = per_hand[0][0], per_hand[1][0]
        scores = {both: min(a[name], b[name]) for name, both in BOTH.items()}
    top = _ranked(scores)
    return {"label": top[0]["label"], "confidence": top[0]["confidence"], "top": top,
            "fingers": fingers}
