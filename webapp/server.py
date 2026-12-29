#!/usr/bin/env python3
"""StructuralPrint local web app — backend.

Serves the single-page UI and exposes POST /analyze, which runs the *real*
pipeline on an uploaded audio file: Demucs 6-stem separation -> 52 structural
features -> calibrated classifier -> AI-likelihood + a self-explaining breakdown.

Run via:  uv run ... uvicorn server:app  (see .claude/launch.json / README)
"""
import os, io, time, uuid, threading, tempfile
import numpy as np
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
STEM_SRC = os.path.join(PROJ, "src", "stem_features_v2.py")
MODEL = os.path.join(HERE, "model", "structuralprint.joblib")
UPLOADS = os.path.join(HERE, "uploads")
os.makedirs(UPLOADS, exist_ok=True)

ALLOWED = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"}
MAX_BYTES = 60 * 1024 * 1024
os.environ.setdefault("SP_CLIP_SECS", "30")  # match training clip length

# ---- human-readable feature labels ---------------------------------------
STEM_LABEL = {"drums": "Drums", "bass": "Bass", "other": "Other / synth",
              "vocals": "Vocals", "guitar": "Guitar", "piano": "Piano / keys"}
FEAT_LABEL = {
    "activity_fraction": "how much of the clip it plays",
    "rms_mean_norm": "its loudness in the mix",
    "env_cv": "how much its loudness fluctuates",
    "n_entrances_per_min": "how often it enters/drops out",
    "rep_mean": "how repetitive it is",
    "rep_lag_peak": "strength of its main repeating loop",
    "n_segments_per_min": "how often it changes section",
    "ssm_std": "how sharply its sections contrast",
    "arr_sync": "how in-sync the instruments start together",
    "n_active_mean": "how many instruments play at once (avg)",
    "n_active_std": "how much the instrument count varies",
    "arrangement_entropy": "how unpredictable the arrangement is",
}

def pretty(name):
    if "__" in name:
        stem, feat = name.split("__", 1)
        return f"{STEM_LABEL.get(stem, stem)}: {FEAT_LABEL.get(feat, feat)}"
    return FEAT_LABEL.get(name, name)

# ---- load model + extractor (Demucs loads once at startup) ---------------
print("loading model bundle ...", flush=True)
B = joblib.load(MODEL)
SCALER, CLF = B["scaler"], B["clf"]
COEF = np.asarray(B["logreg_coef"])
FEAT = B["feat_names"]
S = B["stats"]
MEAN = np.asarray(S["mean"]); STD = np.asarray(S["std"])
AI_MEAN = np.asarray(S["ai_mean"]); HU_MEAN = np.asarray(S["human_mean"])
UNI_AUC = np.asarray(S["uni_auc"])
META = B["meta"]

print("loading Demucs extractor (first run downloads the model) ...", flush=True)
_src = open(STEM_SRC).read().split("\nN_PER_CLASS = globals()")[0]
_ns = {}
exec(compile(_src, STEM_SRC, "exec"), _ns)
song_features = _ns["song_features"]
_LOCK = threading.Lock()
print("ready.", flush=True)

app = FastAPI(title="StructuralPrint")


def analyze_path(path):
    vec, names = song_features(path)
    vec = np.asarray(vec, dtype=np.float64)
    if names != FEAT:  # align to training order if needed
        idx = [names.index(n) for n in FEAT]
        vec = vec[idx]
    z = (vec - MEAN) / STD
    prob = float(CLF.predict_proba(SCALER.transform(vec[None, :]))[0, 1])
    contrib = COEF * z  # signed push toward AI (per standardized feature)

    # top drivers of THIS verdict, by absolute contribution
    order = np.argsort(-np.abs(contrib))
    drivers = []
    for j in order[:7]:
        drivers.append({
            "name": FEAT[j], "label": pretty(FEAT[j]),
            "value": round(float(vec[j]), 4),
            "human_mean": round(float(HU_MEAN[j]), 4),
            "ai_mean": round(float(AI_MEAN[j]), 4),
            "z": round(float(z[j]), 2),
            "contribution": round(float(contrib[j]), 3),
            "toward": "AI" if contrib[j] > 0 else "human",
        })

    # per-stem summary (activity + loudness) for the stem visualization
    stems = []
    for stem in ["drums", "bass", "other", "vocals", "guitar", "piano"]:
        def g(feat, default=0.0):
            n = f"{stem}__{feat}"
            return float(vec[FEAT.index(n)]) if n in FEAT else default
        stems.append({
            "name": stem, "label": STEM_LABEL[stem],
            "activity": round(g("activity_fraction"), 3),
            "loudness": round(g("rms_mean_norm"), 3),
            "repetition": round(g("rep_mean"), 3),
        })

    verdict = "Likely AI-generated" if prob >= 0.5 else "Likely human-made"
    dist = abs(prob - 0.5)
    conf = "high" if dist > 0.35 else "moderate" if dist > 0.15 else "low"
    return {
        "prob_ai": round(prob, 4),
        "verdict": verdict,
        "confidence": conf,
        "drivers": drivers,
        "stems": stems,
        "meta": META,
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use: {', '.join(sorted(ALLOWED))}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(400, "File too large (max 60 MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    tmp = os.path.join(UPLOADS, f"{uuid.uuid4().hex}{ext}")
    with open(tmp, "wb") as f:
        f.write(data)
    t0 = time.time()
    try:
        with _LOCK:  # one Demucs pass at a time
            result = analyze_path(tmp)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {type(e).__name__}: {e}")
    finally:
        try: os.remove(tmp)
        except OSError: pass
    result["filename"] = os.path.basename(file.filename or "audio")
    result["elapsed_s"] = round(time.time() - t0, 1)
    return JSONResponse(result)


@app.get("/health")
async def health():
    return {"ok": True, "meta": META}


# static UI last, so /analyze and /health win
app.mount("/", StaticFiles(directory=os.path.join(HERE, "static"), html=True), name="static")
