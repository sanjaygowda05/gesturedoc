"""End-to-end backend tests with synthetic hand landmarks (no camera needed). Run: pytest -q"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["GESTUREDOC_DATA"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from fastapi.testclient import TestClient

from backend import rules
from backend.main import app
from handsim import hand

client = TestClient(app)
rng = np.random.default_rng(0)

SINGLE = ["open_palm", "fist", "point", "peace", "three", "call_me", "i_love_you",
          "thumbs_up", "thumbs_down", "ok_sign"]


def two(shape, left_shape=None):
    return [hand(shape, rng, "Right", center=(0.3, 0.55)),
            hand(left_shape or shape, rng, "Left", center=(0.7, 0.55))]


def test_builtin_single_hand_gestures():
    for shape in SINGLE:
        for side in ("Right", "Left"):
            hits = sum(rules.classify([hand(shape, rng, side)])["label"] == shape for _ in range(30))
            assert hits >= 27, f"{shape} ({side} hand) recognised {hits}/30"


def test_builtin_two_hand_gestures():
    for shape, both in rules.BOTH.items():
        hits = sum(rules.classify(two(shape))["label"] == both for _ in range(30))
        assert hits >= 27, f"{both} recognised {hits}/30"
    # different shapes on the two hands are not a command
    r = rules.classify(two("open_palm", "fist"))
    assert r["confidence"] < 0.5


def test_default_gestures_and_builtin_predict():
    gestures = client.get("/api/gestures").json()
    labels = {g["label"] for g in gestures}
    assert {"open_palm", "thumbs_up", "both_thumbs_up", "both_point"} <= labels
    # every built-in gesture in the list is one the rules can produce
    producible = set(rules.SINGLE) | {"ok_sign"} | set(rules.BOTH.values()) \
        | {"circle_clockwise", "circle_counterclockwise"}
    assert all(g["label"] in producible for g in gestures if g["builtin"])

    r = client.post("/api/predict", json={"hands": [hand("thumbs_up", rng)]}).json()
    assert r["label"] == "thumbs_up" and r["action"]["value"] == "Yes" and r["hands"] == 1
    r = client.post("/api/predict", json={"hands": two("thumbs_up")}).json()
    assert r["label"] == "both_thumbs_up" and r["action"]["value"] == "generate" and r["hands"] == 2
    assert len(r["fingers"]) == 2

    bad = {"hands": [{"side": "Right", "landmarks": [[0, 0, 0]]}]}
    assert client.post("/api/predict", json=bad).status_code == 422
    assert client.post("/api/predict", json={"hands": []}).status_code == 422


def test_train_and_predict_with_one_and_two_hands():
    # model mode before training -> clear error
    assert client.post("/api/predict", json={"hands": [hand("fist", rng)], "mode": "model"}).status_code == 409

    gestures = client.get("/api/gestures").json()
    gestures.append({"label": "pray", "kind": "word", "value": "Pray"})   # a custom two-hand gesture
    assert client.put("/api/gestures", json=gestures).status_code == 200

    data = {
        "open_palm": lambda: [hand("open_palm", rng)],
        "peace": lambda: [hand("peace", rng, "Left")],
        "point": lambda: [hand("point", rng)],
        "both_fists": lambda: two("fist"),
        "pray": lambda: two("open_palm"),
    }
    for label, make in data.items():
        r = client.post("/api/samples", json={"label": label, "samples": [make() for _ in range(40)]})
        assert r.status_code == 200 and r.json()["count"] == 40, r.text
    assert client.post("/api/samples", json={"label": "nope", "samples": [[hand("fist", rng)]]}).status_code == 400
    assert client.post("/api/samples", json={"label": "pray", "samples": [[]]}).status_code == 422

    m = client.post("/api/train", json={"include_public": False}).json()
    assert m["accuracy"] > 0.9 and len(m["comparison"]) == 3
    assert set(m["labels"]) == set(data)

    r = client.post("/api/predict", json={"hands": two("open_palm"), "mode": "model"}).json()
    assert r["label"] == "pray" and r["action"]["value"] == "Pray"
    # one-hand gestures work with either hand (left hand is mirrored)
    r = client.post("/api/predict", json={"hands": [hand("peace", rng, "Right")], "mode": "model"}).json()
    assert r["label"] == "peace"


def test_public_dataset_training_and_builtin_evaluation():
    from backend import datasets
    info = client.get("/api/datasets").json()
    assert info["available"] and info["samples"] == 4787 and info["license"] == "Apache-2.0"
    assert info["counts"] == {"open_palm": 1522, "fist": 1572, "point": 1356, "ok_sign": 337}

    # built-in rules on 4,787 real hands (2D only, so harder than live use)
    e = client.post("/api/evaluate/builtin").json()
    assert e["n_test"] == 4787 and e["accuracy"] > 0.8
    assert len(e["confusion_matrix"]) == 4 and sum(map(sum, e["confusion_matrix"])) == 4787

    # model trained on the public data plus the user's own samples
    m = client.post("/api/train", json={"include_public": True}).json()
    assert m["accuracy"] > 0.95
    assert {"open_palm", "fist", "point", "ok_sign", "pray"} <= set(m["labels"])
    assert m["public_samples"]["ok_sign"] == 337 and m["public_samples"]["open_palm"] == 1000
    # a real dataset sample is recognised by the trained model
    label, lm = next(r for r in datasets._rows() if r[0] == "ok_sign")
    r = client.post("/api/predict", json={"hands": [{"side": "Right", "landmarks": lm}], "mode": "model"}).json()
    assert r["label"] == "ok_sign" and r["action"]["value"] == "Okay"


def circle_trail(clockwise_on_screen, turns=1.0, r=0.08, aspect=0.75):
    """Index-fingertip path as the page sends it: raw camera coordinates (not mirrored)."""
    t = rng.uniform(0, 6.28) + np.linspace(0, 6.283 * turns, 16) * (1 if clockwise_on_screen else -1)
    x_screen, y = 0.5 + r * np.cos(t), 0.5 + r * np.sin(t)     # what the user sees (mirrored view)
    return np.stack([1 - x_screen, y / aspect], 1).tolist()


def test_moving_gestures():
    m = client.post("/api/evaluate/motion").json()
    assert m["accuracy"] > 0.95 and m["n_test"] > 1000
    point = [hand("point", rng)]
    for cw, label, action in ((True, "circle_clockwise", "speak"), (False, "circle_counterclockwise", "space")):
        hits = 0
        for _ in range(20):
            r = client.post("/api/predict", json={"hands": point, "trail": circle_trail(cw, rng.uniform(0.7, 1.1)),
                                                  "aspect": 0.75}).json()
            hits += r["label"] == label and r["action"]["value"] == action
        assert hits >= 18, f"{label}: {hits}/20"
    # pointing but holding still -> the normal "point" gesture, and the motion is "stop"
    still = [[0.5 + rng.normal(0, 0.001), 0.5 + rng.normal(0, 0.001)] for _ in range(16)]
    r = client.post("/api/predict", json={"hands": point, "trail": still}).json()
    assert r["label"] == "point" and r["motion"]["label"] == "stop"
    # a circle drawn with an open hand is not a moving gesture
    r = client.post("/api/predict", json={"hands": [hand("open_palm", rng)], "trail": circle_trail(True)}).json()
    assert r["label"] == "open_palm"
    assert client.post("/api/predict", json={"hands": point, "trail": [[0, 0]] * 5}).status_code == 422


def test_letters_and_languages():
    W = lambda t: {"kind": "word", "text": t}
    L = lambda t: {"kind": "letter", "text": t}
    C = lambda n: {"kind": "command", "name": n}
    tokens = [W("Hello"), L("R"), L("A"), L("V"), L("I"), C("space"), W("Thank you"), C("bullet"), W("Water")]
    en = client.post("/api/document", json={"title": "T", "tokens": tokens}).json()
    assert en["blocks"] == [{"type": "paragraph", "text": "Hello Ravi Thank you."},
                            {"type": "bullet", "text": "Water."}]
    kn = client.post("/api/document", json={"title": "T", "tokens": tokens, "lang": "kn"}).json()
    assert kn["blocks"][0]["text"] == "ನಮಸ್ಕಾರ Ravi ಧನ್ಯವಾದಗಳು."   # spelled names are not translated
    hi = client.post("/api/document", json={"title": "T", "tokens": [W("Yes")], "lang": "hi"}).json()
    assert hi["blocks"][0]["text"] == "हाँ।"                        # Hindi full stop
    assert client.post("/api/document", json={"title": "T", "tokens": [], "lang": "xx"}).status_code == 422
    langs = client.get("/api/languages").json()
    assert set(langs["languages"]) == {"en", "kn", "hi", "ta", "te", "gu"}
    for lang in ("kn", "hi", "ta", "te", "gu"):     # every default word has every language
        assert all(lang in langs["words"][w] for w in ("hello", "yes", "no", "thank you", "please", "help",
                                                         "okay", "call me", "i love you"))
        r = client.post("/api/pdf", json={"title": "T", "tokens": tokens, "lang": lang})
        # needs an Indian-script font (Windows has Nirmala UI); otherwise a clear message
        assert (r.status_code == 200 and r.content[:4] == b"%PDF") or \
               (r.status_code == 400 and "font" in r.json()["detail"])
    # gestures can be letters
    gestures = client.get("/api/gestures").json() + [{"label": "letter_a", "kind": "letter", "value": "A"}]
    assert client.put("/api/gestures", json=gestures).status_code == 200


def test_templates_and_edited_text():
    W = lambda t: {"kind": "word", "text": t}
    C = lambda n: {"kind": "command", "name": n}
    tpls = client.get("/api/templates").json()
    assert {t["id"] for t in tpls} == {"meeting", "help", "shopping", "letter"}
    for t in tpls:    # every name and heading exists in all six languages
        assert set(t["name"]) == {"en", "kn", "hi", "ta", "te", "gu"}
        assert all(set(s["heading"]) == set(t["name"]) for s in t["sections"])

    # template mode: words grouped by section, empty sections left out
    sections = [{"heading": "Attendees", "tokens": [W("Hello"), W("Yes")]},
                {"heading": "Agenda", "tokens": []},
                {"heading": "Decisions", "tokens": [C("bullet"), W("Okay")]}]
    d = client.post("/api/document", json={"title": "T", "sections": sections}).json()
    assert d["blocks"] == [{"type": "heading", "text": "Attendees"}, {"type": "paragraph", "text": "Hello Yes."},
                           {"type": "heading", "text": "Decisions"}, {"type": "bullet", "text": "Okay."}]

    # edited text comes first and is not translated; gestures are added after it
    base = [{"type": "heading", "text": "My title"}, {"type": "paragraph", "text": "Typed by hand"}]
    d = client.post("/api/document", json={"title": "T", "base_blocks": base, "tokens": [W("Hello")], "lang": "hi"}).json()
    assert d["blocks"] == base + [{"type": "paragraph", "text": "नमस्ते।"}]
    p = client.post("/api/pdf", json={"title": "T", "base_blocks": base, "sections": sections})
    assert p.status_code == 200 and p.content[:4] == b"%PDF"
    assert client.post("/api/document", json={"base_blocks": [{"type": "bad", "text": "x"}]}).status_code == 422
    assert client.post("/api/document", json={"base_blocks": [{"type": "bullet", "text": ""}]}).status_code == 422


def test_new_default_gestures_added_to_saved_list():
    from backend import store
    old = [g for g in store.DEFAULT_GESTURES if not g["label"].startswith("circle")]
    store.set_gestures(old)
    (store.DATA / "gestures_meta.json").write_text('{"defaults_version": 2}')
    labels = [g["label"] for g in client.get("/api/gestures").json()]
    assert "circle_clockwise" in labels and "circle_counterclockwise" in labels
    # removed on purpose later -> stays removed
    store.set_gestures(old)
    assert "circle_clockwise" not in [g["label"] for g in client.get("/api/gestures").json()]
    store.reset_gestures()


def test_old_single_hand_format_still_accepted():
    lm = hand("open_palm", rng)["landmarks"]
    r = client.post("/api/samples", json={"label": "open_palm", "samples": [lm, lm]})
    assert r.status_code == 200, r.text
    r = client.post("/api/predict", json={"landmarks": lm}).json()
    assert r["label"] == "open_palm" and r["hands"] == 1


def test_pages_are_not_cached():
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert client.get("/api/health").json()["version"] == app.version
    js = client.get("/static/app.js").text
    assert f'const APP_VERSION = "{app.version}"' in js   # page and server versions must match


def test_public_demo_is_read_only(monkeypatch):
    from backend import main, store
    monkeypatch.setattr(main, "DEMO", True)
    sample = {"label": "open_palm", "samples": [[hand("open_palm", rng)]]}
    for method, url, body in (("PUT", "/api/gestures", []), ("POST", "/api/gestures/reset", None),
                              ("POST", "/api/samples", sample), ("DELETE", "/api/samples/open_palm", None),
                              ("POST", "/api/train", {})):
        r = client.request(method, url, json=body)
        assert r.status_code == 403, (method, url, r.status_code)
    # using the app still works, and the visitor's PDF is not stored
    assert client.get("/api/health").json()["demo"] is True
    assert client.post("/api/predict", json={"hands": [hand("thumbs_up", rng)]}).json()["label"] == "thumbs_up"
    before = len(list((store.DATA / "exports").iterdir()))
    assert client.post("/api/pdf", json={"title": "x", "tokens": []}).content[:4] == b"%PDF"
    assert len(list((store.DATA / "exports").iterdir())) == before


def test_reset_gestures():
    client.put("/api/gestures", json=[{"label": "x", "kind": "word", "value": "X"}])
    assert len(client.post("/api/gestures/reset").json()) > 10
    assert any(g["label"] == "open_palm" for g in client.get("/api/gestures").json())


def test_document_and_pdf():
    W = lambda t: {"kind": "word", "text": t}
    C = lambda n: {"kind": "command", "name": n}
    tokens = [C("heading"), W("meeting"), W("notes"), C("newline"), W("hello"), W("hello"),
              W("thank you"), C("bullet"), W("please"), W("help"), C("bullet"), W("yes")]
    d = client.post("/api/document", json={"title": "Demo", "tokens": tokens}).json()
    assert d["blocks"] == [
        {"type": "heading", "text": "Meeting Notes"},
        {"type": "paragraph", "text": "Hello thank you."},
        {"type": "bullet", "text": "Please help."},
        {"type": "bullet", "text": "Yes."},
    ]
    p = client.post("/api/pdf", json={"title": "Demo", "tokens": tokens})
    assert p.status_code == 200 and p.content[:4] == b"%PDF"
    assert client.post("/api/pdf", json={"title": "Empty", "tokens": []}).content[:4] == b"%PDF"
