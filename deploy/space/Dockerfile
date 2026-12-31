# StructuralPrint — Hugging Face Docker Space
# Builds the FastAPI app with the real pipeline: Demucs 6-stem separation ->
# 52 structural features -> calibrated classifier. CPU-only.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SP_CLIP_SECS=30 \
    HF_HOME=/app/.cache/hf \
    TORCH_HOME=/app/.cache/torch \
    XDG_CACHE_HOME=/app/.cache

# ffmpeg: decodes mp3/m4a/aac uploads (librosa's backend — without it those
# formats raise NoBackendError). libsndfile: wav/flac/ogg.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only Torch first, from the CPU wheel index, so the image carries no CUDA.
# 2.1.2 is within Demucs 4.0.1's supported torchaudio range.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.1.2 torchaudio==2.1.2

COPY requirements.txt .
RUN pip install -r requirements.txt

# App code — preserve the src/ + webapp/ layout server.py expects
# (HERE=/app/webapp, PROJ=/app, so STEM_SRC=/app/src/stem_features_v2.py).
COPY src/ ./src/
COPY webapp/ ./webapp/

# Bake the Demucs weights into the image so the first request isn't a download.
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs_6s')"

EXPOSE 7860
CMD ["uvicorn", "server:app", "--app-dir", "webapp", "--host", "0.0.0.0", "--port", "7860"]
