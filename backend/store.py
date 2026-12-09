"""Tiny JSON file storage for gestures and recorded landmark samples."""
import json
from pathlib import Path
from threading import Lock

import os
DATA = Path(os.environ.get("GESTUREDOC_DATA", Path(__file__).resolve().parent.parent / "data"))
DATA.mkdir(parents=True, exist_ok=True)
(DATA / "exports").mkdir(exist_ok=True)
_lock = Lock()

# Default gesture vocabulary. kind="word" adds text, kind="command" changes document structure.
# Commands: heading, bullet, newline (document) and undo, clear, generate (interface).
# builtin=True: recognised by backend/rules.py without training. One hand writes words,
# two hands give commands. The same labels can also be recorded and trained.
def _g(label, kind, value, how):
    return {"label": label, "kind": kind, "value": value, "builtin": True, "how": how}


DEFAULT_GESTURES = [
    _g("open_palm", "word", "Hello", "One hand open, all fingers up"),
    _g("thumbs_up", "word", "Yes", "One hand, thumb pointing up"),
    _g("thumbs_down", "word", "No", "One hand, thumb pointing down"),
    _g("peace", "word", "Thank you", "One hand, index and middle finger up (V)"),
    _g("point", "word", "Please", "One hand, only the index finger up"),
    _g("three", "word", "Help", "One hand, index, middle and ring finger up"),
    _g("ok_sign", "word", "Okay", "One hand, thumb and index tip touching, other fingers up"),
    _g("call_me", "word", "Call me", "One hand, thumb and little finger out"),
    _g("i_love_you", "word", "I love you", "One hand, thumb, index and little finger out"),
    _g("both_point", "command", "heading", "Both hands pointing (index finger up)"),
    _g("both_peace", "command", "bullet", "Both hands showing V"),
    _g("both_fists", "command", "newline", "Both hands closed in fists"),
    _g("both_palms", "command", "undo", "Both hands open"),
    _g("both_thumbs_down", "command", "clear", "Both thumbs down"),
    _g("both_thumbs_up", "command", "generate", "Both thumbs up (downloads the PDF)"),
    # moving gestures (backend/motion.py): point with the index finger and draw a circle
    _g("circle_clockwise", "command", "speak",
       "One hand pointing, draw a circle clockwise in the air (reads the document aloud)"),
    _g("circle_counterclockwise", "command", "space",
       "One hand pointing, draw a circle anticlockwise (ends a spelled word)"),
]
# defaults added in later versions are added to an existing saved list once
DEFAULTS_VERSION = 3
ADDED_IN = {3: ["circle_clockwise", "circle_counterclockwise"]}


def _read(name, default):
    p = DATA / name
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return default


def _write(name, obj):
    (DATA / name).write_text(json.dumps(obj))


def get_gestures():
    with _lock:
        g = _read("gestures.json", None)
        meta = _read("gestures_meta.json", {})
        if g is None:
            g = DEFAULT_GESTURES
            _write("gestures.json", g)
        elif meta.get("defaults_version", 2) < DEFAULTS_VERSION:
            have = {x["label"] for x in g}
            for version, labels in ADDED_IN.items():
                if version > meta.get("defaults_version", 2):
                    g = g + [d for d in DEFAULT_GESTURES if d["label"] in labels and d["label"] not in have]
            _write("gestures.json", g)
        if meta.get("defaults_version") != DEFAULTS_VERSION:
            _write("gestures_meta.json", {"defaults_version": DEFAULTS_VERSION})
        return g


def set_gestures(gestures):
    with _lock:
        _write("gestures.json", gestures)


def reset_gestures():
    set_gestures(DEFAULT_GESTURES)
    return DEFAULT_GESTURES


def get_samples():
    with _lock:
        return _read("samples.json", {})


def add_samples(label, items):
    with _lock:
        s = _read("samples.json", {})
        s.setdefault(label, []).extend(items)
        _write("samples.json", s)
        return len(s[label])


def delete_samples(label):
    with _lock:
        s = _read("samples.json", {})
        s.pop(label, None)
        _write("samples.json", s)
