# StructuralPrint — Google Cloud Run (free-tier) container.
# Same real pipeline as the HF bundle: Demucs 6-stem separation ->
# 52 structural features -> calibrated classifier. CPU-only.
# The one Cloud Run difference: listen on the injected $PORT (defaults to 8080).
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
# 2.9.1 is the latest matched torch/torchaudio CPU pair on the index and supports
# numpy 2.x (required by the model bundle); satisfies Demucs 4.1.0's torch range.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.1 torchaudio==2.9.1

COPY requirements.txt .
RUN pip install -r requirements.txt

# App code — preserve the src/ + webapp/ layout server.py expects
# (HERE=/app/webapp, PROJ=/app, so STEM_SRC=/app/src/stem_features_v2.py).
COPY src/ ./src/
COPY webapp/ ./webapp/

# Bake the Demucs weights into the image so the first request isn't a download.
RUN python -c "from demucs.pretrained import get_model; get_model('htdemucs_6s')"

# Cloud Run sends traffic to $PORT (default 8080). Use shell form so it expands;
# fall back to 8080 for local `docker run`.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn server:app --app-dir webapp --host 0.0.0.0 --port ${PORT:-8080}"]
