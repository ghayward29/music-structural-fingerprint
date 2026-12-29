**RESEARCH MEMO**
*AI and the Creative Economy Project*

# Can We Detect AI Music by Its Structure? Cross-Generator Evidence from Suno and Udio

**Griffin Hayward**
December 2026 | Updated Findings (v2)

---

## Executive Summary

This memo updates StructuralPrint, a prototype for detecting AI-generated music from its structure rather than its acoustic surface, with a set of generalization experiments that sharpen — and complicate — the project's original finding.

The first version of this work (May 2026) reported a clean negative result: across sixteen purely compositional features derived from the notes themselves (interval distributions, voice-leading, melodic contour), Suno and Udio outputs were statistically near-indistinguishable from human commercial recordings, with effect sizes below the threshold for practical significance. **That finding stands.** At the symbolic note level — the layer that would survive a human re-performing the music on a real instrument — AI and human music overlap almost completely.

This update asks a different question: if we move from the *symbolic* note level to the *audio-structural* level — how parts repeat, how a track is arranged across its instruments, the self-similarity of its sections — does a detectable signal reappear? The answer is a qualified yes, and the qualifications are the contribution:

1. **In-distribution, structure is highly detectable.** Per-instrument structural features (extracted after six-stem source separation) separate AI from human at **~0.96 AUC** on a balanced Suno+Udio sample — far above the symbolic note-level signal (~0.72).

2. **Across generators, that signal largely collapses.** A model trained on one generator and tested on an *unseen* one drops from ~0.95 to **~0.80 AUC**, and at the default operating point its accuracy falls to near chance. A spectrogram-style self-similarity CNN — strong in-distribution — collapses to **chance (~0.48 AUC)** on an unseen generator.

3. **Most of the "signal" is a generator fingerprint, not durable AI-ness.** A feature-level analysis shows the parts that *transfer* across generators are compositional-repetition and segmentation structure; the parts that *flip direction* between generators — i.e., detect the generator, not AI-ness — are dominated by per-instrument energy and bass characteristics. Restricting to the generator-invariant core lifts held-out performance to ~0.84, but that core cannot be identified from a single generator.

The policy implication is stronger than in v1, not weaker. Even where structural detection *works*, it works by learning the production fingerprint of a specific generator, it is not re-performance-safe, and it degrades sharply the moment a new generator appears. Detection-based governance is therefore structurally condemned to lag the technology it governs. The durable, generator-invariant signature of "AI-ness" is thin. This continues to point toward upstream consent and compensation frameworks rather than downstream detection.

---

## Background and Motivation

Existing AI-music detectors — including the SONICS SpecTTTra model, which reaches ~97% F1 on the SONICS benchmark — operate on acoustic signatures and production artifacts. These are detectable in raw audio but vanish when a human re-performs AI-generated music on a real instrument, re-encodes it, or pitch-shifts it. A guitarist playing Suno's notes on a physical guitar produces audio that would defeat any acoustic detector. That is the robustness gap StructuralPrint was built to probe.

The project distinguishes three layers at which one might look for a signal, from most to least robust against re-performance:

- **Symbolic note level** — interval distributions, voice-leading, melodic contour, derived by transcribing audio to MIDI. These survive re-performance by definition: they are properties of the composition, not the recording. *This is where v1 found nothing.*
- **Audio-structural level** — repetition structure, section self-similarity, per-instrument activity and arrangement, derived from the audio but above the level of raw timbre. These partly survive re-encoding but **not** a genuine human re-performance, since a cover changes the arrangement and mix. *This is the layer this update investigates.*
- **Acoustic level** — spectral and production fingerprints. Highly detectable, not robust at all. *This is where existing detectors operate.*

The guiding question for this update: as we move up from the symbolic level toward the acoustic level, where does a detectable signal first reappear, and how durable is it?

---

## Methodology

### Dataset

All experiments use the SONICS dataset (Rahman et al., ICLR 2025): 49,074 AI-generated songs from Suno and Udio alongside human commercial recordings. Crucially, the AI corpus is **mixed across two generators** (~25.4k Suno, ~23.6k Udio), which makes a true held-out-generator test possible.

The generalization experiments use a balanced sample of **600 songs**: 300 AI (156 Suno + 144 Udio) and 300 human. The two-generator composition of the AI half is what allows training on one generator and testing on the other.

### Two feature sets

**Symbolic note-level (v1).** Demucs stem separation → Basic Pitch (ONNX) polyphonic transcription per stem → music21 merge into a multi-track score → 28 note-level features, of which 16 are "truly compositional" (interval-based, re-performance-safe). Reported in full in the May 2026 memo.

**Audio-structural, per-instrument (this update).** Demucs `htdemucs_6s` six-stem separation (drums, bass, other, vocals, guitar, piano) → eight structural features per stem (self-similarity statistics, repetition period and strength, onset/segment density, activity fraction, energy envelope variation) → plus four cross-stem features. **52 features total.** Alongside these, a whole-song self-similarity model (a two-branch network reading a 128×128 chroma self-similarity-matrix image plus scalar macro-structural features) serves as the v5 baseline.

### Evaluation protocol

All models are evaluated with honest, leak-free **5-fold stratified out-of-fold (OOF)** cross-validation, with identical folds reused across every feature set so that only the feature set changes. Two regimes are compared:

- **In-mixture** — both generators appear in training (the standard, and the regime in which almost all published AI-music detection is evaluated).
- **Held-out generator** — train on one generator plus half the human songs; test on the *other* generator plus the disjoint other half of the human songs. The human split is disjoint to rule out human-identity leakage. This is the realistic test of whether a detector generalizes to a generator it has never seen.

Two classifier families are used throughout: L2 logistic regression on standardized features, and histogram gradient boosting.

---

## Results

### 1. Symbolic note level: near-complete overlap (v1, confirmed)

Of 16 purely compositional features, only two exceeded a small effect size — `all_interval_leap` (Cohen's *d* = 0.33) and `mel_interval_std` (*d* = 0.23); the remaining 14 were negligible (*d* < 0.2), with within-class spread roughly four times the between-class difference. A logistic-regression classifier on these features reached ~0.72 accuracy in-distribution and failed to generalize to out-of-distribution human recordings. **At the symbolic level, AI and human music are near-indistinguishable.** (Full feature table in the May 2026 memo.)

### 2. Audio-structural level, in-mixture: strong signal

Moving to audio-structural features, a detectable signal reappears — and it is large when both generators are present in training:

| Model (in-mixture, 5-fold OOF) | Features | AUC |
|---|---|---|
| Symbolic note-level (logistic regression) | 16–28 | ~0.72 |
| Whole-song self-similarity model | SSM image + macros | ~0.89 |
| **Per-instrument structural (gradient boosting)** | **52** | **~0.96** |
| Per-instrument + whole-song, combined | 62 | ~0.96 |
| Per-instrument + whole-song, learned stack | — | ~0.96 |

The per-instrument representation is the strongest, and it largely subsumes the whole-song view: combining or stacking the two adds essentially nothing in-distribution (≤0.01 AUC). Whatever the whole-song model contributes is nearly redundant with what the per-instrument model already captures.

### 3. The generalization test: held-out generator

This is the central new result. When the test generator is removed from training entirely, the in-mixture numbers above do not hold:

| Model | In-domain AUC | Held-out-generator AUC | Drop |
|---|---|---|---|
| Per-instrument, logistic regression | ~0.95 | **0.82** | −0.13 |
| Per-instrument, gradient boosting | ~0.95 | **0.78** | −0.18 |
| Whole-song self-similarity CNN | ~0.84 | **0.48 (chance)** | −0.36 |

Three things stand out. First, the per-instrument model retains real but much-reduced signal on an unseen generator (~0.80 AUC), and at the default decision threshold its accuracy falls to roughly 0.61–0.68 — only modestly above chance. Second, the **simpler linear model generalizes better than the gradient-boosted one** (0.82 vs 0.78): the flexible model spends its capacity memorizing generator-specific quirks that do not transfer. Third, and most striking, the **whole-song self-similarity CNN collapses to chance** across generators despite being strong in-distribution — it had been detecting the texture of a specific generator's spectrograms, not a durable property of AI music.

### 4. What transfers, and what is just a fingerprint

To see *why* the signal degrades, each of the 52 per-instrument features was scored by how consistently it separates AI from human **in the same direction** within each generator. Features that point the same way in both Suno and Udio carry generalizable "AI-ness"; features that flip direction between generators are detecting the generator itself.

- **40 of 52 features are directionally consistent; 12 flip.**
- **The flippers (generator-specific) are dominated by bass and per-instrument energy:** bass repetition and activity, bass and piano and vocal loudness characteristics. Suno and Udio simply render bass and loudness differently, so anything keyed to per-instrument energy detects the generator, not the AI-ness.
- **The transferring features are compositional-repetition and segmentation structure:** how often phrases repeat (guitar, vocals), how the music segments over time, overall cross-stem activity. These are the structural, arrangement-level signals rather than the timbral ones.
- **Restricting to the generator-invariant core (12 features) lifts held-out performance** to ~0.82 (gradient boosting) / **~0.84 (logistic regression)**, above the full 52-feature model.
- **But the core cannot be found from one generator.** A leak-free selector that keeps the features most discriminative *within a single training generator* actually *hurts* held-out performance (~0.72–0.76), because in-generator discriminativeness rewards fingerprinting. Identifying the robust, transferable features *requires* training across multiple generators.

---

## Interpretation

### What this means technically

The v1 negative result is not overturned; it is located. At the symbolic note level — the only level that is genuinely re-performance-safe — AI and human music remain near-indistinguishable. A detectable signal reappears only at the audio-structural level, and it comes with three caveats that together undercut its usefulness for governance:

1. **It is not re-performance-safe.** The per-instrument and whole-song features are audio-derived. A human covering an AI track changes the arrangement and mix and erases this signal, exactly as it erases the acoustic signal.
2. **It is largely a generator fingerprint.** Much of the in-distribution performance is the model learning how a particular generator renders bass, loudness, and texture. Remove the generator from training and ~0.16 AUC of signal disappears; use a spectrogram model and essentially all of it does.
3. **The durable component is thin and hard to isolate.** A generator-invariant core exists (compositional-repetition structure), worth ~0.84 AUC held-out, but it can only be recovered by training across several generators — and SONICS contains only two. A generator unlike both Suno and Udio could be harder still.

In short: as we climb from the symbolic toward the acoustic level, a signal does reappear — but it reappears as production fingerprint before it reappears as durable AI-ness, and detection rides mostly on the former.

### Why the generalization framing matters

Almost all published AI-music detection, including the 97%-F1 acoustic benchmark, is evaluated in-mixture — with the test generators represented in training. This update shows how much that flatters the results. The honest question for any deployed detector is not "can it separate the generators it was trained on?" but "what does it do on the next generator?" On that question, a strong in-mixture model (~0.96) is a mediocre-to-poor real-world one (~0.80, or chance for the CNN variant).

---

## Policy Implications

The refined technical picture strengthens, rather than weakens, the case made in v1.

- **Detection-based governance is condemned to lag.** Because the detectable signal is largely a per-generator fingerprint, every new generator requires fresh labeled data and retraining before it can be detected — and detection is weakest precisely in the window after a new generator launches and before anyone has collected its outputs. Consent and compensation regimes built on "is this AI?" inherit this lag as a permanent structural weakness.

- **Re-performance remains an unpatched hole.** Even the strongest structural detector here is audio-dependent and does not survive a human cover. The one level that would survive — the symbolic note level — shows no signal. There is no detection layer that is both effective and re-performance-robust.

- **The durable influence is diffuse, which is itself the finding.** That AI generators are near-indistinguishable at the compositional level, and detectable mainly through generator-specific production artifacts, is consistent with the v1 thesis: these models have absorbed the compositional vocabulary of human music so completely that what remains detectable is surface, not substance. Artists cannot point to a copied phrase; the influence operates at the level of learned statistical regularities.

This continues to favor **upstream mechanisms** over downstream detection: mandatory training-data disclosure, opt-out before training rather than after, compensation models that recognize diffuse structural influence without requiring proof of specific copying, and collective-licensing frameworks (analogous to ASCAP/BMI) that distribute revenue from AI generators to the artists whose vocabulary those generators reproduce.

### A reframe

As in v1, the sharper question may not be "is this AI-generated?" but "whose musical DNA does it carry?" The inability to detect AI generation durably at the structural level makes the provenance question more urgent, not less.

---

## Limitations

- **Two generators only.** The held-out-generator test uses Suno and Udio, the two generators in SONICS. A generator unlike both could generalize worse. True robustness evidence needs a third, genuinely held-out generator.
- **Modest sample.** The generalization experiments use 600 songs (300/300); held-out test sets of ~290 give AUC estimates with real variance. Below-chance point estimates for the CNN should be read as "≈ chance," not as reliable anti-transfer.
- **The invariant core is an upper bound.** The 12-feature core was selected with knowledge of both generators, so its ~0.84 held-out figure is an oracle ceiling, not an achievable out-of-the-box number.
- **Audio-dependence.** The per-instrument and whole-song features are not re-performance-invariant; they do not address the re-performance gap that motivated the project.
- **Hand-crafted features.** Structural features are hand-designed; learned representations might capture transferable structure these miss.
- **Human songs via YouTube.** Variable audio quality may affect extraction, though the disjoint-human split controls for human-identity leakage in the generalization test.

---

## References

Rahman, M.A., Hakim, Z.I.A., Sarker, N.H., Paul, B., & Fattah, S.A. (2025). *SONICS: Synthetic Or Not — Identifying Counterfeit Songs.* International Conference on Learning Representations (ICLR 2025).

Défossez, A., et al. (2021). *Hybrid Transformers for Music Source Separation.* [Demucs / htdemucs]

Ni-Hahn, S., Zhu, R., Yin, J., Jiang, Y., Rudin, C., & Mak, S. (2026). *AutoSchA: Automatic Hierarchical Music Representations via Multi-Relational Node Isolation.* AAAI-26.

Raffel, C. (2016). *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching.* PhD Thesis, Columbia University. [Lakh MIDI Dataset]

---

*StructuralPrint is an open prototype at github.com/ghayward25/music-structural-fingerprint. Feature data underlying this analysis is available upon request. Training on the SONICS dataset was conducted under CC BY-NC 4.0 for non-commercial research purposes. All performance figures are honest 5-fold out-of-fold cross-validation; "in-mixture" and "held-out-generator" regimes are distinguished explicitly throughout.*
