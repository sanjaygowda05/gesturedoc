"""GestureDoc backend (FastAPI). Run: uvicorn backend.main:app --reload"""
import mimetypes
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from . import datasets, ml, motion, organizer, pdfgen, rules, store, templates, translate

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

app = FastAPI(title="GestureDoc", version="3.4")

# Public demo mode (set GESTUREDOC_DEMO=1 on a hosted copy): visitors can use the app but cannot change
# the shared gestures, samples or model, and PDFs are not kept on the server. Off on your own computer.
DEMO = os.environ.get("GESTUREDOC_DEMO") == "1"
CHANGES_DATA = {("PUT", "/api/gestures"), ("POST", "/api/gestures/reset"), ("POST", "/api/samples"), ("POST", "/api/train")}


@app.middleware("http")
async def protect_demo(request, call_next):
    method, path = request.method, request.url.path.rstrip("/")
    if DEMO and ((method, path) in CHANGES_DATA or (method == "DELETE" and path.startswith("/api/samples"))):
        return JSONResponse({"detail": "This public demo is read-only. Run GestureDoc on your own computer to record and train."}, 403)
    return await call_next(request)


@app.middleware("http")
async def no_stale_pages(request, call_next):
    """Make the browser check for a newer index.html / app.js / style.css on every load, so an
    updated app never runs with an old cached script. The large MediaPipe files may stay cached."""
    response = await call_next(request)
    path = request.url.path
    if not path.startswith(("/api", "/static/vendor/", "/static/models/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _check_landmarks(v):
    if len(v) != 21 or any(len(p) != 3 for p in v):
        raise ValueError("landmarks must be 21 points of [x, y, z]")
    return v


class Gesture(BaseModel):
    label: str = Field(min_length=1, max_length=30, pattern=r"^[A-Za-z0-9_\-]+$")
    kind: str = Field(pattern="^(word|letter|command)$")   # letter = spelled one at a time
    value: str = Field(min_length=1, max_length=60)
    builtin: bool = False
    how: str = Field("", max_length=160)


class Hand(BaseModel):
    side: str = Field("Right", pattern="^(Left|Right)$")
    landmarks: List[List[float]]

    @field_validator("landmarks")
    @classmethod
    def _v(cls, v):
        return _check_landmarks(v)


def _is_bare_landmarks(x):
    """Older pages sent one hand as a bare list of 21 [x, y, z] points."""
    return isinstance(x, list) and bool(x) and isinstance(x[0], list) and bool(x[0]) \
        and isinstance(x[0][0], (int, float))


class SampleBatch(BaseModel):
    label: str
    samples: List[List[Hand]]   # each sample = the 1 or 2 hands seen in one frame

    @model_validator(mode="before")
    @classmethod
    def _accept_old_format(cls, data):
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            data = {**data, "samples": [[{"side": "Right", "landmarks": s}] if _is_bare_landmarks(s) else s
                                        for s in data["samples"]]}
        return data

    @field_validator("samples")
    @classmethod
    def _v(cls, v):
        if any(not 1 <= len(s) <= 2 for s in v):
            raise ValueError("each sample must contain 1 or 2 hands")
        return v


class PredictIn(BaseModel):
    hands: List[Hand] = Field(min_length=1, max_length=2)
    mode: str = Field("builtin", pattern="^(builtin|model)$")
    # index-fingertip path (16 [x, y] positions, one every 40 ms) for moving gestures; optional
    trail: Optional[List[List[float]]] = None
    aspect: float = Field(0.75, gt=0.2, lt=5)   # camera image height / width

    @field_validator("trail")
    @classmethod
    def _t(cls, v):
        if v is not None and (len(v) != motion.LENGTH or any(len(p) != 2 for p in v)):
            raise ValueError(f"trail must be {motion.LENGTH} points of [x, y]")
        return v

    @model_validator(mode="before")
    @classmethod
    def _accept_old_format(cls, data):
        if isinstance(data, dict) and "hands" not in data and "landmarks" in data:
            data = {**data, "hands": [{"side": "Right", "landmarks": data["landmarks"]}]}
        return data


class Token(BaseModel):
    kind: str
    text: Optional[str] = None
    name: Optional[str] = None


class Block(BaseModel):
    type: str = Field(pattern="^(heading|paragraph|bullet)$")
    text: str = Field(min_length=1, max_length=2000)


class Section(BaseModel):
    heading: str = Field(max_length=100)
    tokens: List[Token] = []


class DocIn(BaseModel):
    title: str = "Gesture Document"
    author: str = ""
    tokens: List[Token] = []
    lang: str = Field("en", pattern="^(" + "|".join(translate.LANGUAGES) + ")$")
    base_blocks: List[Block] = []              # text the user edited by hand; shown first, never translated
    sections: Optional[List[Section]] = None   # template mode: tokens grouped by section


def _blocks(body: "DocIn"):
    """Edited text first, then what the gestures wrote (grouped under section headings with a template)."""
    blocks = [b.model_dump() for b in body.base_blocks]
    if body.sections is not None:
        for s in body.sections:
            part = organizer.organize([t.model_dump() for t in s.tokens], body.lang)
            if part:                           # empty sections are left out of the document
                blocks += ([{"type": "heading", "text": s.heading}] if s.heading else []) + part
    else:
        blocks += organizer.organize([t.model_dump() for t in body.tokens], body.lang)
    return blocks


@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version, "demo": DEMO, "model_trained": ml.MODEL_PATH.exists()}


@app.get("/api/gestures")
def get_gestures():
    return store.get_gestures()


@app.put("/api/gestures")
def put_gestures(items: List[Gesture]):
    labels = [g.label for g in items]
    if len(labels) != len(set(labels)):
        raise HTTPException(400, "Gesture labels must be unique.")
    store.set_gestures([g.model_dump() for g in items])
    return {"saved": len(items)}


@app.post("/api/gestures/reset")
def reset_gestures():
    return store.reset_gestures()


@app.get("/api/samples/summary")
def samples_summary():
    return {k: len(v) for k, v in store.get_samples().items()}


@app.post("/api/samples")
def add_samples(batch: SampleBatch):
    if batch.label not in {g["label"] for g in store.get_gestures()}:
        raise HTTPException(400, "Unknown gesture label.")
    samples = [[h.model_dump() for h in s] for s in batch.samples]
    return {"label": batch.label, "count": store.add_samples(batch.label, samples)}


@app.delete("/api/samples/{label}")
def delete_samples(label: str):
    store.delete_samples(label)
    return {"deleted": label}


class TrainIn(BaseModel):
    include_public: bool = True


@app.post("/api/train")
def train(body: Optional[TrainIn] = None):
    try:
        return ml.train(include_public=(body or TrainIn()).include_public)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/datasets")
def get_datasets():
    return {**datasets.info(),
            "motion": {"available": motion.available(), "samples": sum(motion.counts().values()),
                       "counts": motion.counts()}}


@app.post("/api/evaluate/builtin")
def evaluate_builtin():
    try:
        return datasets.evaluate_builtin()
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/evaluate/motion")
def evaluate_motion():
    try:
        return motion.get_metrics()
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/templates")
def get_templates():
    return templates.TEMPLATES


@app.get("/api/languages")
def languages():
    return translate.info()


@app.get("/api/metrics")
def metrics():
    return ml.get_metrics() or {}


@app.post("/api/predict")
def predict(body: PredictIn):
    hands = [h.model_dump() for h in body.hands]
    if body.mode == "builtin":
        result = rules.classify(hands)
    else:
        try:
            label, conf, top = ml.predict(hands)
        except FileNotFoundError as e:
            raise HTTPException(409, str(e))
        result = {"label": label, "confidence": conf, "top": top}
    # moving gestures: one hand pointing (index finger up) while drawing a circle in the air
    if body.trail and len(hands) == 1 and motion.available():
        m_label, m_conf, m_top = motion.classify(body.trail, body.aspect)
        result["motion"] = {"label": m_label, "confidence": m_conf}
        pointing = rules.classify_hand(hands[0]["landmarks"])[0]["point"] >= 0.5
        if pointing and m_label.startswith("circle"):
            result.update(label=m_label, confidence=m_conf, top=m_top)
    action = next((g for g in store.get_gestures() if g["label"] == result["label"]), None)
    return {**result, "action": action, "hands": len(hands)}


@app.post("/api/document")
def document(body: DocIn):
    blocks = _blocks(body)
    return {"title": body.title, "blocks": blocks, "lang": body.lang,
            "text": organizer.plain_text(body.title, blocks)}


@app.post("/api/pdf")
def pdf(body: DocIn):
    blocks = _blocks(body)
    try:
        data = pdfgen.build_pdf(body.title, blocks, body.author, body.lang)
    except ValueError as e:
        raise HTTPException(400, str(e))
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", body.title).strip("_") or "document"
    name = f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    if not DEMO:                       # a public demo does not keep visitors' documents
        (store.DATA / "exports" / name).write_bytes(data)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
