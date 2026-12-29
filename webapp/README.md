# StructuralPrint — local web app

Drop an audio file into a locally-hosted page and get an AI-generated-music
likelihood, with a self-explaining breakdown of *why*. Everything runs on your
machine; no audio is uploaded anywhere.

## What it does

1. **Separates** the track into 6 stems with Demucs (`htdemucs_6s`).
2. **Measures** 52 structural features (per-stem behaviour over time + how the
   stems fit together) via the project's `stem_features_v2.py`.
3. **Scores** them with a calibrated classifier trained on the Echoes corpus
   (12 AI generators, 4,468 tracks) vs the Free Music Archive.
4. **Explains** the verdict: the stems it found and the structural traits that
   pushed the score, with direction.

## Run it

Requires [`uv`](https://docs.astral.sh/uv/) (no manual venv needed).

```bash
uv run --python 3.11 \
  --with fastapi --with uvicorn --with python-multipart --with joblib \
  --with numpy --with scipy --with scikit-learn --with librosa --with soundfile \
  --with torch --with torchaudio --with demucs \
  uvicorn server:app --app-dir webapp --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>. (In the Claude desktop app, the
`structuralprint` launch config starts it for you.)

First launch downloads the Demucs model if it isn't cached. Analysis takes
~10–20 s per song (stem separation is the slow part). A 30-second excerpt is used.

## Retrain the model

```bash
uv run --python 3.11 --with numpy --with scipy --with scikit-learn --with joblib \
  python webapp/train_model.py
```

Reads `~/echoes_data/arm_pool2000.npz` and writes `webapp/model/structuralprint.joblib`.

## Files

| File | Role |
|------|------|
| `server.py` | FastAPI backend: `/analyze`, `/health`, static UI |
| `train_model.py` | trains + saves the production model |
| `static/` | single-page UI (`index.html`, `styles.css`, `app.js`) |
| `model/structuralprint.joblib` | trained scaler + classifier + class stats |

## Caveats

- A likelihood, not proof — best read with other evidence.
- Known blind spot: **MusicGen** (instrumental, loosely-structured output looks
  human on the compositional traits this tool reads).
