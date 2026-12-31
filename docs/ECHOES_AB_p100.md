# Separator A/B: Demucs vs DeFormer-S (p100, 4-generator LOPO)

Head-to-head of the stem separator under the **identical** LOPO harness
(`echoes_lopo.py`), on the **same** track set — only the separator differs:
- **demucs** — `htdemucs_6s` (6 stems, MIT), the production separator.
- **deformer** — DeFormer-S (12 stems → mapped to the 6 htdemucs slots, CC-BY-NC).

Tracks are basename-aligned so both arms score the **same 692 tracks**:
**400 AI** (acestep, audioldm, brev, diffrhythm — 100 each) + **292 human** (FMA).
This is a 4-generator slice (the four run through DeFormer at p100), not the full
12-generator corpus. Same harness config, `SEED=0`, `N_HUMAN_SPLITS=5`.

### Separator A/B: demucs vs deformer (mean LOPO AUC)

| model | arm | demucs AUC | deformer AUC | Δ (B−A) | demucs gap | deformer gap |
|---|---|---|---|---|---|---|
| logreg | all | 0.691 ±0.089 | 0.670 ±0.091 | -0.021  _−_ | +0.145 | +0.184 |
| logreg | consistency | 0.634 ±0.044 | 0.600 ±0.044 | -0.033  _−_ | +0.132 | +0.129 |
| logreg | lowvar | 0.648 ±0.050 | 0.633 ±0.067 | -0.014 | +0.139 | +0.159 |
| hgb | all | 0.768 ±0.070 | 0.761 ±0.063 | -0.007 | +0.143 | +0.159 |
| hgb | consistency | 0.706 ±0.034 | 0.711 ±0.038 | +0.004 | +0.147 | +0.146 |
| hgb | lowvar | 0.731 ±0.045 | 0.723 ±0.043 | -0.008 | +0.150 | +0.158 |

±x = std of per-held-provider AUC (across-provider spread). Δ = deformer − demucs;
**+** / _−_ mark |Δ| ≥ 0.02. Decision bar: adopt only if Δ ≥ +0.02–0.03 beyond the
spread **without widening the gap** (see [`DEFORMER_AB_PLAN.md`](DEFORMER_AB_PLAN.md) §4).

**Mean Δ across 6 model×arm cells: −0.013.**

## Verdict — reject; stay on Demucs

DeFormer **fails the adoption bar on both criteria**:
1. **No lift.** Mean Δ = −0.013 (the wrong direction). No cell reaches +0.02; the
   best DeFormer manages is +0.004 (hgb/consistency), well inside the ±0.03–0.09
   human-split spread. The headline hgb/all is a tie that leans to Demucs
   (0.768 vs 0.761).
2. **No gap narrowing.** DeFormer's generalization gap is equal or **wider** in
   five of six cells (e.g. hgb/all +0.159 vs +0.143; logreg/all +0.184 vs +0.145).

So the extra stems DeFormer resolves (12 vs 6) do **not** add cross-generator
structural signal — htdemucs's 6-stem split already exposes everything the
compositional features read. Combined with the license (DeFormer is
CC-BY-NC, research-only; htdemucs is MIT), **production stays on Demucs** — here
the technically-neutral choice is also the commercially-safe one.

Sanity check: demucs hgb/all = **0.768** reproduces the full-corpus Demucs
baseline (**≈0.765**) on this 4-generator slice, so the harness and feature
pipeline are consistent across the Demucs and DeFormer runs.

## Provenance / reproduce

- **NPZ_A (demucs):** `~/echoes_data/echoes_perstem_full.npz` (full 12-gen Demucs
  run; basename-aligned down to the 400 + 292 above).
- **NPZ_B (deformer):** `features/echoes_perstem_deformer_p100.npz` on Drive
  (400 AI via DeFormer Design-A on an A100, + 292 FMA humans; 2 humans dropped on
  `NoBackendError` from truncated range-fetched MP3s, so 292 not 294).
- **Harness:** [`src/echoes_ab_compare.py`](../src/echoes_ab_compare.py) with
  `ALIGN_BASENAMES=True`, which execs [`src/echoes_lopo.py`](../src/echoes_lopo.py)
  once per arm under one shared config.
- Run locally (CPU), December 2026.

> Note: LogReg rows emit matmul overflow/divide warnings on some folds
> (near-constant columns after scaling in the slim arms); the tree model (HGB),
> which drives the decision, is unaffected. The LogReg cells all point the same
> direction regardless.
