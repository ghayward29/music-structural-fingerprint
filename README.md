# StructuralPrint

**StructuralPrint detects AI-generated music by reading a song's compositional structure
— how instruments are arranged over time — rather than acoustic surface or watermarks.**

It separates a track into instrument stems, measures ~50 structural features of the
arrangement (per-stem activity, interplay, rhythmic and harmonic organisation), and
scores it with a calibrated classifier. Because the signal lives in *composition* rather
than *codec artifacts*, it holds up where surface-level detectors fail: on generators it
was never trained on, and on tracks that have been re-encoded, pitch/time-shifted, or
otherwise manipulated to defeat artifact detectors.

## How it works

```
Audio (MP3/WAV/FLAC/M4A)
  └─ Demucs htdemucs_6s ───────── 6-stem separation (vocals, drums, bass, guitar, piano, other)
       └─ per-stem analysis ────── central 30 s window @ 44.1 kHz
            └─ stem_features_v2 ── ~52 structural features (per-stem + cross-stem interplay)
                 └─ calibrated HistGradientBoosting ── P(AI) + feature drivers
```

The production model (`webapp/model/structuralprint.joblib`) is trained with
**leave-one-provider-out (LOPO)** cross-validation — each generator is held out of
training in turn — so the reported numbers reflect generalisation to *unseen* generators,
not memorisation of a known one.

## Results

- **In-distribution:** cross-validated AUC ≈ 0.94.
- **Cross-generator (the honest test):** on a 12-generator leave-one-provider-out
  evaluation over the Echoes corpus, mean held-out AUC ≈ 0.76–0.84 depending on the pool,
  with guitar/arrangement features the stable core of the signal. A whole-song CNN
  baseline collapses to ≈ chance (0.48) under the same cross-generator split — showing the
  per-stem *structural* signal is what generalises.
- **Adversarial robustness:** against a suite of manipulations (MP3 re-encode, speed/pitch
  shift, slow+reverb, noise, clipping, gain, stem-split, polarity), StructuralPrint holds
  its verdict on ~92% of attacked tracks. On Google Lyria tracks — out-of-distribution for
  every detector tested — it flags 7/8 vs 1/8 for an open neural SOTA detector (SONICS).

See [`docs/`](docs/) for the full research memos and the Echoes LOPO write-up, and the live
**Benchmark** page in the web app for the detector comparison.

## Web app

A local FastAPI app: drop in an audio file and get P(AI), a verdict, the top structural
drivers, and the per-stem breakdown. Nothing is uploaded — analysis runs on the machine.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# FFmpeg is required for Demucs audio loading (macOS: brew install ffmpeg)

uvicorn webapp.server:app --port 8000
# open http://localhost:8000  — Detector · Methods & Story · Benchmark
```

(Retrain the bundled model with `python webapp/train_model.py` once feature pools exist.)

## Repository layout

```
.
├── src/                       # current pipeline — per-stem structural features
│   ├── stem_features_v2.py    #   Demucs 6-stem → ~52 features (central 30 s window)
│   ├── echoes_extract.py      #   feature extraction over the Echoes cross-generator corpus
│   ├── echoes_lopo.py         #   leave-one-provider-out cross-generator evaluation
│   ├── build_arms.py          #   assemble training pools (AI + FMA human negatives)
│   └── sample_pool.py · fetch_pool.py · run_pool_humans.py
├── webapp/                    # FastAPI detector app
│   ├── server.py              #   API + scoring (reuses src/stem_features_v2.py)
│   ├── train_model.py         #   trains webapp/model/structuralprint.joblib
│   └── static/                #   detector · methods · benchmark pages
├── docs/                      # research memos (PDF/MD), Echoes LOPO results, v5 explainer
├── notebooks/                 # echoes_colab.ipynb — GPU extraction + LOPO run
├── legacy/                    # earlier symbolic/MIDI + piano-roll-CNN phase (v1–v5, see below)
├── data/                      # data directory layout (contents mostly not committed)
└── requirements.txt
```

## Earlier phase (symbolic / MIDI, v1–v5) — `legacy/`

The project began with a different hypothesis: that AI music could be detected from
*note-level* structure after transcribing audio to MIDI (Demucs → Basic Pitch → music21 →
28 melody/all-notes features → logistic regression, plus a piano-roll CNN). On 964 matched
SONICS songs that approach found AI and human commercial music **structurally
near-indistinguishable at the note level** (all Cohen's *d* < 0.35), topping out at ~72–74%
accuracy. That null result motivated the move to per-stem *arrangement* features, which is
the current pipeline. All of that earlier code, its models (`legacy/classifier/`), and the
version-by-version experiments (`legacy/experiments/`) are preserved under `legacy/` for
reference; see [`legacy/classifier/README.md`](legacy/classifier/README.md) for the model
version history.

## Data

- **AI training data** — SONICS dataset (Suno + Udio), CC BY-NC 4.0, from
  [kaggle.com/datasets/awsaf49/sonics-dataset](https://www.kaggle.com/datasets/awsaf49/sonics-dataset);
  and the **Echoes** cross-generator corpus (AI-only, 12 generators) paired with matched
  FMA human originals as negatives.
- **Human data** — FMA (Free Music Archive) clips. Large corpora are not committed; see
  [`data/README.md`](data/README.md) for layout and reproduction.
- Feature vectors and large binaries are not redistributed; the trained model bundle is the
  primary shareable artifact.

## License

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE): free for research, study, and other noncommercial use; commercial use is reserved by the author.

## Citations

**SONICS dataset:**
> Awsaf, Abdullah Al, et al. "SONICS: Synthetic Or Not — Identifying Contrasted Songs."
> *arXiv preprint* arXiv:2408.14858 (2024).

**Demucs (source separation):** Défossez, A. "Hybrid Transformers for Music Source Separation." *ICASSP 2023.*
