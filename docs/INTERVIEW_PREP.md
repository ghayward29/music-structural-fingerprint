# StructuralPrint — Interview Prep

*Study sheet for the Bessemer interview. Detecting AI-generated music from compositional structure.*

---

## 1. The one-liner (say this first)

> "StructuralPrint tests whether you can detect AI-generated music from the **composition itself** — the notes, intervals, and phrase structure — rather than from the audio 'sound.' The headline result is almost more interesting than a detector would've been: modern AI music is **structurally indistinguishable** from human commercial music at the note level, which has real implications for how you'd actually govern AI music."

## 2. The 60-second version

Existing AI-music detectors (e.g. the SONICS **SpecTTTra** model, ~97% F1) work on **acoustic artifacts** — production fingerprints in the raw audio. The problem: those signatures vanish the moment someone **re-performs** an AI track on a real instrument, **re-encodes** it, or **pitch-shifts** it. That's the robustness gap.

So the project works one layer deeper: transcribe audio → MIDI, then measure **compositional** features (melodic intervals, harmonic rhythm, voice-leading, phrase/cadence structure) — things that should survive a human cover. Trained on 964 songs: on the **purely compositional** features, AI and human are nearly identical (Cohen's *d* < 0.35 on all). Adding **macro-structural** features that need the audio reaches **83% accuracy / 0.92 AUC** — but that reintroduces the audio dependence, which is itself a finding.

## 3. How it works (the pipeline — know this cold)

```
Audio (MP3/WAV)
 → Demucs (htdemucs)   stem separation: vocals, bass, other — drums dropped (non-pitched)
 → Basic Pitch (ONNX)  polyphonic transcription, per stem → MIDI
 → music21             merge stems into one multi-track score, parse note events
 → feature extraction  28 note-level features (+ 10 macro audio features in v6)
 → classifier          Logistic Regression (shipped) / HistGradientBoosting (best)
```

- **Why stem separation first:** full-mix transcription muddles cross-instrument intervals. Separating then transcribing per stem gives cleaner per-voice note data. Drums excluded (non-pitched).
- **Basic Pitch** (Spotify's open model) — run the **ONNX** backend specifically to dodge a TensorFlow/Apple-Silicon bug.
- There's also a **note-graph** representation (`pipeline.py`): notes → directed graph with three edge types — **onset** (simultaneity/harmony), **voice** (smooth melodic succession), **rest** (phrase boundary). Modeled on the **AutoSchA** Schenkerian-analysis GNN paper. ⚠️ **Honesty flag:** the GNN depth-scoring step is a **stub** (returns 0.5 for every note). The graph is built and visualized, but the Schenkerian GNN isn't trained. Don't claim a working GNN.

## 4. The features (the heart of it)

**28 note-level features** = 14 on the **melody** line only (`mel_*`) + the same 14 on **all notes** merged (`all_*`). The base 14:
- **Interval distribution:** mean, std, and a histogram in Schenkerian motion categories — unison / step (1–2 semitones) / skip (3–4) / leap (5–7) / large-leap (≥8)
- **Harmonic rhythm:** mean & std of how often the active pitch-class set changes (1-sec windows)
- **note_density**, **rhythmic_cv** (coefficient of variation of inter-onset intervals — low = rigid quantization, a suspected AI tell), **pitch_range**, **stepwise_ratio**, **cadence_count**

Melody identified by: vocal keyword in part/instrument name → else the **highest-mean-pitch part** (melody-on-top heuristic).

**Crucial distinction:** of the 28, only **16 are "truly compositional"** (interval-based ones that survive re-performance). The rest — density, range, rhythmic CV, harmonic rhythm, cadence count — are **sensitive to transcription/recording quality**, so the memo excludes them from the main claim. *This distinction is the intellectual core of the project.*

## 5. The models & the numbers (be precise)

| Model | Features | Accuracy | Notes |
|---|---|---|---|
| L2 Logistic Regression (shipped primary) | 28 note-level | **0.72** (F1 0.74) | SONICS v5 |
| L1 Lasso Logistic Regression | 28 note-level | **0.74** (F1 0.76) | Sparse / interpretable |
| **v6 merged, HistGradientBoosting** | **38 (28 note + 10 macro)** | **0.83 / AUC 0.92** | **← where the "83%" number is documented** |
| **v4 dual-input CNN+MLP** (`structural_print_v4.pt`) | 128×128 SSM image + 5 scalar macros | — (Colab run, not saved locally) | **← the résumé's "CNN/MLP"**; experiment |
| Simple piano-roll CNN (`model.pth`) | 512×128 MIDI piano-roll image | — (not re-measured on SONICS) | *separate* earlier prototype, "second opinion" |

**10 macro-structural features** behind the lift: chroma self-similarity-matrix stats (symmetry, novelty decay, avg similarity, diagonal dominance), chord-compression ratio, phrase-repetition fidelity, **chorus edit-distance**, beat-periodicity entropy, detected harmonic cadences, tempo-stability variance.

⚠️ **Two honesty flags — rehearse, don't get ambushed:**
1. **"CNN/MLP classifier" is REAL — it's the v4 dual-input model** (`experiments/structuralprint_training_v4.py`, `StructuralPrintV4`): a 3-conv **CNN branch** reading the 128×128 self-similarity-matrix image + a 2-layer **MLP branch** reading 5 scalar macro features, fused into an FC head → sigmoid. So the résumé is accurate, not a fabrication. The one thing to pin down: the **83% / 0.92 AUC headline is documented for the merged-38 gradient-boosting model**; the v4 CNN/MLP's own accuracy was a Colab run and **isn't saved in the local files**. If asked, distinguish honestly: *"The CNN/MLP is my v4 architecture; the 83% is the lineage's best result (I went logreg → CNN/MLP → gradient boosting)."* Pull the v4 number from your Colab/Drive output if you want 83% to point specifically at the CNN/MLP. (Note: there's also a *separate, simpler* piano-roll CNN in `train_classifier.py`/`model.pth` — don't confuse the two.)
2. **The 83% depends on audio-derived macro features** (chroma, chorus edit-distance) — *not* re-performance-invariant. So the best number slightly undercuts the "survives re-performance" thesis. The purely compositional signal is only ~72–74%, and the 16 re-performance-safe features weaker still. Owning this makes you *more* credible.

## 6. The headline finding + why it matters

On 964 matched songs, **no single compositional feature separates AI from human by more than a small effect size:**
- `all_interval_leap`: *d* = 0.325 (AI uses slightly more leaps)
- `mel_interval_std`: *d* = 0.229 (AI melodies slightly more variable)
- All other 14: *d* < 0.2 (negligible). Within-class spread is ~4× the between-class difference → near-total overlap.

**Framing that makes it a finding, not a failure:** a powerful generative model trained on human music reproduces the *statistical distribution* of that music — so detection from those same statistics becomes impossible. Suno/Udio have **internalized the compositional vocabulary** of commercial pop so completely it's invisible at the note level.

## 7. The "so what" — VC / policy angle

- **It undercuts detection-based governance.** Can't build consent/compensation on "is this AI?" if AI output is compositionally identical to human — and acoustic detectors already fail under re-performance.
- **It strengthens the case for *upstream* governance:** training-data disclosure, opt-out *before* training, and **collective licensing (ASCAP/BMI-style)** that compensates for diffuse structural influence rather than demanding proof of a copied phrase.
- **The reframe (best line):** *"The right question isn't 'is this AI-generated?' — it's 'whose musical DNA does it carry?'"* The **artist-fingerprinting** component (cosine similarity of a song's feature vector vs known-artist profiles) gestures at this provenance question. Early, informal — don't oversell.

## 8. Limitations (name them before they do)

- Only **pop/hip-hop** (SONICS genres). Baroque counterpoint, jazz, non-Western might show bigger gaps.
- **964 songs** is modest; held-out test sets small → wide confidence intervals.
- Early AI data was **Suno-only**; a Suno-trained model may miss Udio/MusicLM.
- **Hand-crafted** features — learned representations might catch structure these miss.
- Real songs from **YouTube** (variable quality → transcription noise).
- Run on real artists (John Denver, James Arthur, Bruno Mars), the structural classifier gave **confidently wrong** answers — evidence it learned dataset noise, not generalizable signal. (Very honest to volunteer.)

## 9. Methodological-maturity story (shows growth)

Versions, if asked how it evolved: **v1–v4** had a **train/inference mismatch** — human data was native MIDI while AI data was transcribed through Basic Pitch, so the classifier partly detected *transcription artifacts*, not composition. **v5 (SONICS)** fixed it by running **both classes through the identical Demucs+Basic Pitch pipeline** — first fully coherent run. "I found my own confound and corrected it" signals rigor.

---

## Likely questions, crisp answers

- **"Why not just use the 97% acoustic detector?"** → It dies under re-performance / re-encoding / pitch-shift; I wanted a composition-level signal that survives a human cover.
- **"Isn't 72% basically useless?"** → Yes — and that's the result. The *negative* finding (AI ≈ human compositionally) is the contribution, with policy teeth.
- **"How'd you get to 83% then?"** → Macro-structural audio features (chroma self-similarity, chorus repetition structure) via gradient boosting — but those need audio, so they trade away the re-performance robustness. Honest tension.
- **"What would you do with more time?"** → Bigger/multi-generator dataset, learned (GNN) representations over the note graph instead of hand-crafted features, push the provenance/fingerprinting angle.

---

## Quick facts to have on the tip of your tongue

- **Dataset:** SONICS (Rahman et al., ICLR 2025). 964 songs = 500 AI (Suno + Udio) + 464 human (YouTube).
- **Stack:** Demucs · Basic Pitch (ONNX) · music21 · networkx · scikit-learn · PyTorch (CNN) · Flask (web app).
- **Best model:** v6 merged 38-feature HistGradientBoosting → 0.83 held-out accuracy, 0.92 AUC.
- **Baseline:** ~52% (near-balanced classes). Note-level-only: ~72–74%.
- **Theory basis:** Schenkerian analysis (deep structural voice-leading); note-graph modeled on AutoSchA.
- **Repo:** github.com/ghayward25/music-structural-fingerprint
