# Echoes cross-generator (LOPO) results — full corpus

Leave-One-Provider-Out evaluation of StructuralPrint's per-stem structural
features on the full [Echoes](https://huggingface.co/datasets/Octavian97/Echoes)
corpus: **4,468 AI tracks across 12 generators**, 30 s clips, `htdemucs_6s`
→ 52 features (6 stems × 8 + 4 cross-stem). Human negatives are sourced from
the Free Music Archive (FMA). Run on an M5 (CPU), December 2026.

## Design: matched vs FMA

Echoes ships **AI-only**, so the human class had to come from FMA. To separate
*real signal* from a *genre/corpus shortcut*, we evaluate three human-negative
sets against the same AI side:

| Arm | Human negatives | Question it isolates |
|-----|-----------------|----------------------|
| **matched** | 294 — the exact FMA source songs the Echoes generators were seeded from | Clean AI-vs-its-own-sources baseline |
| **random-294** | 294 unmatched FMA clips (same size) | Does *matching itself* change the result? |
| **pool-2000** | 2,000 unmatched, genre-balanced FMA clips | Does the signal survive a large, diverse negative set (fixes the 15:1 imbalance)? |

## Headline (HistGradientBoosting, all 52 features)

| Arm | In-domain 5-fold AUC | **Mean LOPO AUC** | Gen. gap | Balanced acc |
|-----|----------------------|-------------------|----------|--------------|
| matched (294)   | 0.888 | **0.763** | +0.125 | 0.54 |
| random-294      | 0.899 | **0.770** | +0.129 | 0.54 |
| pool-2000       | 0.935 | **0.841** | +0.094 | **0.74** |

LogReg (robust linear baseline), all features: mean LOPO 0.67 (matched),
0.67 (random-294), 0.68 (pool-2000).

## Findings

1. **Matching makes no difference (matched ≈ random-294, 0.763 vs 0.770).**
   If the detector were exploiting a genre/content shortcut, the content-matched
   negatives would have scored *lower*. They don't. The per-stem signal is not a
   corpus artifact — it reads structure, not genre.

2. **Class balance was the real limiter.** 294 → 2,000 negatives lifts AUC
   0.77 → 0.84 and balanced accuracy 0.54 → 0.74. At 15:1 the model ranked well
   (AUC) but could not make usable thresholded decisions; a balanced negative
   class fixes that. The gain is from negative-class volume/diversity, not from
   matching (random-294 ≈ matched-294 controls content).

3. **musicgen is the consistent blind spot** — held-out AUC ≈ 0.50 in every arm
   (and < 0.5 under slimmed feature sets: its structure sits on the human side).
   Other held-out generators reach 0.79–0.92 in the balanced arm.

4. **Feature selection does not help.** The "consistency" and "lowvar"
   invariant-core arms underperform all-52 features in every human set.

5. **Stable core** (features retained across folds): guitar
   (`activity_fraction`, `rms_mean_norm`, `n_segments_per_min`, `env_cv`,
   `rep_*`), piano (`rep_*`, `activity_fraction`), drums (`activity_fraction`,
   `rms_mean_norm`, `env_cv`), `bass__n_entrances/segments_per_min`,
   `n_active_*` — instrument activity, arrangement density and repetition
   (compositional structure), not energy fingerprints.

## Takeaway

On a 12-generator leave-one-out test, StructuralPrint's per-stem features
**generalize to unseen generators** (balanced-arm cross-gen AUC ≈ 0.84,
in-domain ≈ 0.93), the result **survives a content-matched control**, and it
**degrades gracefully** — one generator (musicgen) defeats it. This is the
opposite of the whole-song CNN baseline, which collapsed to ~chance on unseen
generators.

## Separator A/B: does a 12-stem separator help? (No)

We tested whether swapping the 6-stem `htdemucs_6s` separator for the 12-stem
**DeFormer-S** improves cross-generator generalization, on a basename-aligned
4-generator slice (acestep, audioldm, brev, diffrhythm — 100 each + 292 FMA
humans, the same 692 tracks per arm, identical harness).

**Result: reject — DeFormer does not help.** Mean Δ (DeFormer − Demucs) across
6 model×arm cells = **−0.013** (wrong direction), no cell clears the +0.02–0.03
adoption bar, and the generalization gap is equal-or-wider in 5/6 cells. The
headline HGB/all is a tie leaning to Demucs (**0.768 vs 0.761**) — and 0.768
reproduces the full-corpus Demucs baseline (≈0.765) on this slice. The extra
stems add no cross-generator structural signal the 6-stem split doesn't already
expose. Production stays on Demucs (MIT); DeFormer (CC-BY-NC) buys nothing here.
Full table and verdict: [`ECHOES_AB_p100.md`](ECHOES_AB_p100.md).

## Reproduce

```
sample_pool.py       # genre-stratified unmatched FMA pool ids (excludes matched)
fetch_pool.py        # range-fetch the pool clips from fma_large.zip
run_pool_humans.py   # extract 52-dim features for the pool (hang-proof worker)
build_arms.py        # assemble matched / random-294 / pool-2000 npz variants
echoes_lopo.py       # LOPO engine (run per arm via NPZ=...)
```

Clip length via `SP_CLIP_SECS` (30 s here). Local paths in the pool scripts
point at `~/echoes_data/`; adjust for your environment.
