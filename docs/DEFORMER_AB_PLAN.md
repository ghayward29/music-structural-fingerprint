# DeFormer-S vs Demucs — stem-separator A/B plan

**Question.** Does swapping the stem separator from Demucs `htdemucs_6s` (6 stems)
to Meta's DeFormer (12 stems) improve StructuralPrint's **cross-generator**
detection — i.e. the mean leave-one-provider-out (LOPO) AUC on the Echoes
corpus — while holding the feature logic and the LOPO harness constant?

**Why it's only a research experiment.** DeFormer's released weights are
**CC-BY-NC 4.0** (noncommercial). Even a clear win does **not** go into the
production webapp model, which stays on Demucs (MIT) so the repo keeps its
commercial option (PolyForm NC, see `LICENSE`). The payoff here is *signal*: if
finer instrument separation carries more compositional fingerprint, that
justifies (a) sourcing a commercially-licensed 12-stem separator later, or
(b) using the finding to reweight the existing 6-stem features.

---

## 1. The integration surface is tiny

Everything downstream of separation is reused byte-for-byte. The only thing that
changes is the stem audio.

In [`src/stem_features_v2.py`](../src/stem_features_v2.py):

| What | Where | Role |
|---|---|---|
| `_MODEL = get_model("htdemucs_6s")` | lines 37–39 | load separator |
| `def separate(mix) -> (6,2,N) @ 44100` | lines 76–84 | **the swap point** |
| `STEMS = ['drums','bass','other','vocals','guitar','piano']` | line 29 | stem order/names |
| `DRUM_STEMS = {'drums'}` | line 30 | MFCC-vs-chroma routing |
| `def cross_features(...)` **hard-codes 6** (`range(6)`, `2**np.arange(6)`) | lines 208–224 | cross-stem features |
| `song_features(path)` loops `STEMS` | lines 227–243 | per-track feature vector (~52) |

The Echoes driver [`src/echoes_extract.py`](../src/echoes_extract.py) already
exec's only the **head** of `stem_features_v2.py` (defs + model load, dropping
the `run()` driver) and reuses `song_features()`. So pointing it at a different
separator is a one-file change; the LOPO harness
[`src/echoes_lopo.py`](../src/echoes_lopo.py) is untouched.

---

## 2. Two designs (run A first)

### Design A — matched taxonomy (apples-to-apples separator quality) — **primary**
Map DeFormer's 12 stems **down** to the same 6 htdemucs categories
(drums / bass / other / vocals / guitar / piano) by summing related stems, then
compute the **identical ~52 features** and run the **identical** LOPO.
- Isolates one variable: *"does a better separator improve the same features?"*
- Code change: only `separate()` + the model load. `STEMS`, `DRUM_STEMS`,
  `cross_features`, `song_features`, and `echoes_lopo.py` are unchanged.
- Features are directly comparable to the existing Demucs run.

### Design B — expanded taxonomy (finer resolution) — optional follow-up
Use all 12 DeFormer stems as their own feature groups.
- Tests *"does finer instrument resolution add compositional signal?"*
- Code change is larger: generalize `STEMS`/`DRUM_STEMS` to 12 names **and
  un-hard-code `cross_features`** from 6 → `len(STEMS)` (the `range(6)`, the
  `2**np.arange(6)` arrangement bitmask → 2¹² codes, and `n_active` over 12).
  Feature count roughly doubles (~100), so LOPO behaviour (esp. HGB overfit)
  must be re-read, not assumed.
- Only worth doing if Design A already shows the separator helps.

**Stem map (names confirmed from the HF model card; grouping frozen in
[`src/deformer_separate.py`](../src/deformer_separate.py) `STEM_MAP`).**
DeFormer's 12 stems, in documented output order:
`drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys,
sitar, sfx, strings`. Design A groups them into the 6 htdemucs categories:

| htdemucs stem | DeFormer stems summed |
|---|---|
| drums  | drums |
| bass   | bass |
| vocals | vocals |
| guitar | ac_guitar + e_guitar |
| piano  | piano + keys |
| other  | wind + pitched_perc + sitar + sfx + strings |

Two things the card does **not** state, so the wrapper prints them on the first
call (`_probe`) and they get frozen then: (a) whether `separator.separate()`
wants a torch tensor or an ndarray (`DEFORMER_INPUT_TORCH`, default torch), and
(b) each returned stem's array shape/dtype (handled defensively by
`_stem_to_2xN`). The smoke run below surfaces both.

---

## 3. Keep the A/B honest (only the separator may vary)

- **Same corpus**: reuse the exact Echoes tracks and the exact FMA human
  negatives from the Demucs run (same files, same `MAX_PER_PROVIDER`).
- **Same harness**: identical `SEED`, `N_HUMAN_SPLITS`, `HUMAN_TEST_FRAC`, arms
  (`all`/`consistency`/`lowvar`), and both models (LogReg + HGB).
- Produce `features/echoes_perstem_deformer.npz` alongside the existing
  `echoes_perstem.npz`; run `echoes_lopo.py` on each with the same config block.

---

## 4. Metrics & decision rule

Primary: **mean LOPO AUC** and the **generalization gap** (in-domain pooled
5-fold AUC − mean LOPO AUC), per model/arm, same as the current readout.
Baseline to beat (Demucs, HGB): **mean LOPO ≈ 0.765, gap ≈ +0.08**.

Secondary: per-held-provider AUC (does DeFormer rescue the weakest generators?),
and whether the LogReg "stable core" features change.

Noise band: the harness already averages `N_HUMAN_SPLITS` human resamples —
report the spread across splits so a "win" isn't inside the noise.

**Decision:**
- **Adopt the finding** (→ pursue a commercial 12-stem separator or reweight
  features) only if DeFormer lifts mean LOPO AUC by **≥ +0.02–0.03** beyond the
  human-split spread **without widening the gap**.
- **Reject** if it's within noise or only improves in-domain (that's just
  separation quality the generalization doesn't use).
- Either way, **production stays on Demucs** (license).

---

## 5. Compute — needs a paid GPU (a free T4 will not do)

Our own prior testing: **DeFormer-S OOMs on a free Colab T4 even at fp16**; it
needs roughly a **24–40 GB** GPU. Options, cheapest first:

1. **Colab Pro, L4 (24 GB)** — recommended. DeFormer-S (46 M) fits comfortably;
   L4 is the default Pro GPU. Lowest-friction path.
2. **Colab Pro+ / pay-as-you-go A100 (40 GB)** — headroom; needed if we ever try
   DeFormer-M/L (up to 156 M) or Design B at scale.
3. **Split-ONNX export** (`sfrav/DeFormer_s_onnx_split`, claims <5 GB, *unverified*)
   on a free T4 — a gamble: adds an onnxruntime integration path, only helps the
   S variant, and must be validated for numerical parity before any result is
   trusted. Fallback only, not the plan of record.

Staged to cap spend:
- **Smoke (5 tracks)** — confirm the DeFormer wrapper returns 6 mapped stems at
  44.1 kHz, features compute with no NaNs, freeze the stem map, and **measure
  s/track** (DeFormer is heavier than Demucs — this sets the full-run cost).
- **Pilot (~100/provider)** — run both separators through the identical harness,
  read the gap. Decide go/no-go on the full run from this.
- **Full (300/provider, matching the existing run)** — only if the pilot clears
  the decision threshold.

---

## 6. Deliverables

- **[DONE]** [`src/deformer_separate.py`](../src/deformer_separate.py) — loads
  DeFormer (`load_model`/`Separator`), exposes
  `separate(mix) -> (6,2,N) @ 44100` in htdemucs order via the frozen 12→6 map,
  with a one-time `_probe()` and defensive shape adapters. Pure-numpy logic
  (map coverage, grouped-sum, shape normalization) is unit-tested green; the
  torch/DeFormer path runs only on the GPU.
- **[DONE]** `SEPARATOR` toggle in
  [`src/echoes_extract.py`](../src/echoes_extract.py): `"demucs"` (default) or
  `"deformer"`. It monkeypatches the separator inside the reused
  `song_features()`, so features + LOPO are untouched. DeFormer output defaults
  to `features/echoes_perstem_deformer.npz` (keeps the Demucs run intact).
- **[DONE]** [`src/echoes_ab_compare.py`](../src/echoes_ab_compare.py) — runs
  the *same* LOPO harness (reused from `echoes_lopo.py`) on both feature files
  and prints a markdown table: mean LOPO AUC ± across-provider spread, Δ (B−A)
  flagged at |Δ|≥0.02, and the gap per model/arm. Deterministic-harness and
  signal-direction logic unit-tested green.
- **[TODO, on GPU]** `features/echoes_perstem_deformer.npz`, then run
  `echoes_ab_compare.py` and paste its table into
  [`docs/ECHOES_LOPO_RESULTS.md`](ECHOES_LOPO_RESULTS.md).

## 7. How to run the smoke test (Colab Pro, L4)

After accepting the gate at hf.co/facebook/deformer and installing the DeFormer
package (its documented setup is pixi), in a GPU runtime:

```python
BASE = "/content/drive/MyDrive/.../StructuralPrint"
import os; os.system("hf auth login")   # once; or set HF_TOKEN

# smoke: 5 AI tracks from ONE provider, DeFormer-S
SEPARATOR        = "deformer"
DEFORMER_CKPT    = "deformer_s.pt"
MAX_PER_PROVIDER = 5
OUT_NPZ          = BASE + "/features/_smoke_deformer.npz"
exec(open(BASE + "/code/echoes_extract.py").read())
```

Read the `>> DeFormer probe` block it prints on the first track and **freeze**:
the returned stem shape, and whether the ndarray input path was needed (if
`separate()` errors on the torch tensor, set `DEFORMER_INPUT_TORCH = False` and
re-run). Confirm the 12 printed names match `DEFORMER_STEMS` (no
`!! name mismatch`). Note the printed **s/track** — that × corpus is the full-run
cost. Then scale to the pilot (`MAX_PER_PROVIDER = 100`, drop `OUT_NPZ` to use
the default `…_deformer.npz`) and read the comparison directly:

```python
NPZ_A = BASE + "/features/echoes_perstem.npz"            # demucs
NPZ_B = BASE + "/features/echoes_perstem_deformer.npz"   # deformer
OUT_MD = BASE + "/docs/_deformer_ab_table.md"
exec(open(BASE + "/code/echoes_ab_compare.py").read())
```

**Effort:** Design A code is done; remaining cost is GPU extraction time
(≈ measured s/track × corpus). Design B is a second pass only if A pays off.
