"""
app/main.py - Phase 3: REST API + web interface (FastAPI).

Endpoints
  POST /api/v1/translate   {"source_text", "source_lang", "target_lang"}
                           -> {"status", "translated_text", "confidence_score", "inference_latency_ms",
                               "source" (model | translation_memory), "confidence_label", "warning", "unknown_words"}
  POST /api/v1/feedback    "Report Inaccurate Translation" -> saved in SQLite (app/feedback.db)
  GET  /api/v1/feedback    list saved reports (for future retraining)
  GET  /api/v1/languages   supported language codes
  GET  /health             model status
  GET  /                   web interface (app/static/index.html, Bootstrap 5)
  GET  /gradio             the same translator built with Gradio (extra demo, same model and database)

Language codes (from the project instructions):
  eng_Latn = English, bcl_South = Viracnon (Southern Catanduanes Bikol), bcl_North = Pandan Bikol (Northern)

Run from the repository root:
  uvicorn app.main:app --host 127.0.0.1 --port 8000
Model selection (environment variables):
  BIKOL_BACKEND   ct2 (default when outputs/ct2-bikol-int8 exists) or hf
  BIKOL_CT2_DIR   default outputs/ct2-bikol-int8
  BIKOL_ADAPTER   default outputs/lora-bikol (folder or Hugging Face Hub id) - used by the hf backend
"""
import os
import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import bikol_config as C  # noqa: E402
from bikol_translator import Translator  # noqa: E402
from app.guard import Guard, confidence_label  # noqa: E402

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("BIKOL_FEEDBACK_DB", os.path.join(APP_DIR, "feedback.db"))
CT2_DIR = os.environ.get("BIKOL_CT2_DIR", os.path.join(ROOT, "outputs", "ct2-bikol-int8"))
ADAPTER = os.environ.get("BIKOL_ADAPTER", os.path.join(ROOT, "outputs", "lora-bikol"))
BASE_MODEL = os.environ.get("BIKOL_BASE_MODEL", C.BASE_MODEL)
BACKEND = os.environ.get("BIKOL_BACKEND", "ct2" if os.path.isdir(CT2_DIR) else "hf")
MAX_CHARS = 500


def api_decoding():
    """(beam size, vmap) for the web app: BIKOL_BEAMS / BIKOL_VMAP, else the setting chosen by
    scripts/tune_decoding.py (results/decoding_tuning.md), else beam 4 without vmap."""
    beams, vmap = C.NUM_BEAMS, False
    tuned = os.path.join(ROOT, "results", "decoding_tuning.md")
    if os.path.exists(tuned):
        import re
        m = re.search(r"Chosen for the web app: beam size (\d+)(?:, vmap (on|off))?", open(tuned, encoding="utf-8").read())
        if m:
            beams, vmap = int(m.group(1)), m.group(2) == "on"
    if os.environ.get("BIKOL_BEAMS"):
        beams = int(os.environ["BIKOL_BEAMS"])
    if os.environ.get("BIKOL_VMAP"):
        vmap = os.environ["BIKOL_VMAP"].lower() in ("1", "true", "on", "yes")
    return beams, vmap


NUM_BEAMS, USE_VMAP = api_decoding()

state = {"translator": None, "error": None, "loaded_at": None, "guard": None}
lock = threading.Lock()          # one translation at a time (keeps latency stable and the tokenizer safe)


def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source_lang TEXT NOT NULL,
            target_lang TEXT NOT NULL,
            source_text TEXT NOT NULL,
            translated_text TEXT NOT NULL,
            suggested_translation TEXT,
            comment TEXT,
            confidence_score REAL)""")


def load_model():
    state["guard"] = Guard(os.path.join(ROOT, "data"))
    try:
        if BACKEND == "ct2":
            state["translator"] = Translator("ct2", ct2_dir=CT2_DIR, num_beams=NUM_BEAMS, use_vmap=USE_VMAP)
        else:
            state["translator"] = Translator("hf", base_model=BASE_MODEL, adapter=ADAPTER, num_beams=NUM_BEAMS)
        state["translator"].translate(["Good morning."], "eng_Latn", "bcl_South", batch_size=1)   # warm-up
        state["loaded_at"] = datetime.now(timezone.utc).isoformat()
    except Exception as e:          # keep the server up and report the problem on /health
        state["error"] = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(app):
    init_db()
    load_model()
    yield


app = FastAPI(title="Catanduanes Bikol NMT API", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")


class TranslateRequest(BaseModel):
    source_text: str = Field(..., examples=["Hain ka maduman?"])
    source_lang: str = Field(..., examples=["bcl_North"])
    target_lang: str = Field(..., examples=["eng_Latn"])
    use_memory: bool = Field(True, description="return the validated corpus translation when the input is a corpus sentence")


class FeedbackRequest(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str
    translated_text: str
    suggested_translation: Optional[str] = None
    comment: Optional[str] = None
    confidence_score: Optional[float] = None


def error(code, message):
    return JSONResponse(status_code=code, content={"status": "error", "message": message})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return error(422, "Invalid request body: " + "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors()))


def check_langs(src, tgt):
    if src not in C.LANGUAGES:
        return f"Unknown source_lang '{src}'. Use one of: {', '.join(C.LANGUAGES)}"
    if tgt not in C.LANGUAGES:
        return f"Unknown target_lang '{tgt}'. Use one of: {', '.join(C.LANGUAGES)}"
    if src == tgt:
        return "source_lang and target_lang must be different."
    return None


class NotReady(Exception):
    pass


def run_translation(text, src, tgt, use_memory=True):
    """Shared by the REST API and the Gradio page. Raises ValueError (bad input) or NotReady (model)."""
    text = (text or "").strip()
    if not text:
        raise ValueError("source_text is empty.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"source_text is too long (max {MAX_CHARS} characters).")
    msg = check_langs(src, tgt)
    if msg:
        raise ValueError(msg)
    guard = state["guard"]
    t0 = time.perf_counter()
    memory = guard.lookup(text, src, tgt) if (use_memory and guard) else None
    if memory is not None:                      # validated human translation from the corpus
        return {"status": "success", "translated_text": memory, "confidence_score": 1.0,
                "inference_latency_ms": int(round((time.perf_counter() - t0) * 1000)),
                "source": "translation_memory", "confidence_label": "verified", "warning": None, "unknown_words": []}
    if state["translator"] is None:
        raise NotReady(f"Model not loaded. {state['error'] or 'Still loading, try again.'}")
    with lock:
        t0 = time.perf_counter()
        out = state["translator"].translate([text], src, tgt, batch_size=1)[0]
        latency = (time.perf_counter() - t0) * 1000
    conf = round(out["confidence"], 2)
    warning, unknown = guard.check(text, src, conf) if guard else (None, [])
    return {"status": "success", "translated_text": out["text"], "confidence_score": conf,
            "inference_latency_ms": int(round(latency)),
            "source": "model", "confidence_label": confidence_label(conf), "warning": warning, "unknown_words": unknown}


def save_feedback(d):
    """Shared by the REST API and the Gradio page. Returns the new row id."""
    msg = check_langs(d.get("source_lang"), d.get("target_lang"))
    if msg:
        raise ValueError(msg)
    if not (d.get("source_text") or "").strip():
        raise ValueError("source_text is empty.")
    conf = d.get("confidence_score")
    with sqlite3.connect(DB_PATH) as db:
        cur = db.execute(
            "INSERT INTO feedback (created_at, source_lang, target_lang, source_text, translated_text, suggested_translation, "
            "comment, confidence_score) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), d["source_lang"], d["target_lang"], d["source_text"].strip()[:MAX_CHARS],
             (d.get("translated_text") or "").strip()[:MAX_CHARS], (d.get("suggested_translation") or "").strip()[:MAX_CHARS] or None,
             (d.get("comment") or "").strip()[:500] or None, float(conf) if conf is not None else None))
        return cur.lastrowid


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    try:
        return run_translation(req.source_text, req.source_lang, req.target_lang, req.use_memory)
    except ValueError as e:
        return error(400, str(e))
    except NotReady as e:
        return error(503, str(e))


@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    try:
        fid = save_feedback(req.model_dump())
    except ValueError as e:
        return error(400, str(e))
    return {"status": "success", "feedback_id": fid, "message": "Thank you! Your report was saved for future retraining."}


@app.get("/api/v1/feedback")
def list_feedback(limit: int = 100):
    with sqlite3.connect(DB_PATH) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (max(1, min(limit, 1000)),)).fetchall()
    return {"status": "success", "count": len(rows), "items": [dict(r) for r in rows]}


@app.get("/api/v1/languages")
def languages():
    return {"status": "success", "languages": [{"code": k, "name": v[0]} for k, v in C.LANGUAGES.items()]}


@app.get("/health")
def health():
    return {"status": "ok" if state["translator"] else "error", "backend": BACKEND, "num_beams": NUM_BEAMS,
            "vmap": bool(state["translator"] and getattr(state["translator"], "use_vmap", False)),
            "model": CT2_DIR if BACKEND == "ct2" else f"{BASE_MODEL} + {ADAPTER}",
            "loaded_at": state["loaded_at"], "error": state["error"]}


@app.get("/")
def index():
    return FileResponse(os.path.join(APP_DIR, "static", "index.html"))


# ---- Gradio version of the interface at /gradio (extra; the Bootstrap page above is the main UI) ----
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no tracking calls at startup
try:
    import gradio as gr
    from app.gradio_ui import build_demo

    def _gradio_translate(text, src, tgt):
        try:
            return run_translation(text, src, tgt)
        except NotReady as e:
            raise ValueError(str(e))

    app = gr.mount_gradio_app(app, build_demo(_gradio_translate, save_feedback), path="/gradio")
except ImportError:          # gradio not installed: the API and the Bootstrap page still work
    pass
