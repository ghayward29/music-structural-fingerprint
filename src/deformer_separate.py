# deformer_separate.py
# ---------------------------------------------------------------------------
# Design A (matched-taxonomy) separator backend for the DeFormer vs Demucs A/B
# (see docs/DEFORMER_AB_PLAN.md). Drop-in replacement for the `separate()` in
# stem_features_v2.py: same contract, so the ~52 features and the LOPO harness
# are reused UNCHANGED and only the separator varies.
#
#   separate(mix) : mix = float ndarray (2, N) @ 44100
#                -> float32 ndarray (6, 2, N) @ 44100, in htdemucs STEMS order
#                   ['drums','bass','other','vocals','guitar','piano']
#
# DeFormer emits 12 stems; we SUM them down to the same 6 categories htdemucs
# uses (the frozen STEM_MAP below), compute the identical features, and compare
# mean LOPO AUC. DeFormer weights are CC-BY-NC 4.0 -> research only; production
# stays on Demucs (MIT).
#
# Colab wiring (echoes_extract.py picks this up via SEPARATOR="deformer"):
#   SEPARATOR      = "deformer"
#   DEFORMER_CKPT  = "deformer_s.pt"        # 46M; "deformer_m.pt" = 152.5M
#   exec(open(BASE + "/code/deformer_extract.py")...)   # see echoes_extract.py
#
# Install (repo is gated): accept the access form at hf.co/facebook/deformer,
# then `hf auth login`, then install the DeFormer package from
# github.com/facebookresearch/DeFormer (its documented setup is pixi).
#
# TWO THINGS THE SMOKE RUN MUST FREEZE (the HF card doesn't state them):
#   (a) the input type separator.separate() wants (torch tensor vs ndarray), and
#   (b) each returned stem's array shape/dtype.
# The one-time _probe() below PRINTS both on the first call; set the two flags
# marked [FREEZE] once you've seen that output, then trust it.
# ---------------------------------------------------------------------------

import os
import numpy as np

try:
    import torch
except Exception:                      # torch should already be present on Colab
    torch = None

# ---- config (override via globals before exec) ---------------------------
DEFORMER_CKPT   = globals().get("DEFORMER_CKPT", "deformer_s.pt")   # deformer_s.pt | deformer_m.pt | deformer_paper*.pt
DEFORMER_REPO   = globals().get("DEFORMER_REPO", "facebook/DeFormer")
DEFORMER_DEVICE = globals().get("DEFORMER_DEVICE", "cuda" if (torch and torch.cuda.is_available()) else "cpu")
TARGET_SR       = int(globals().get("TARGET_SR", 44100))            # contract SR shared with stem_features_v2 (_SR)

# [FREEZE] input adapter: True -> pass separate() a torch tensor (2,N); False -> pass the (2,N) ndarray.
# The card's example feeds it read_audio()'s output; type is unstated. Default to torch (it's a torch model).
DEFORMER_INPUT_TORCH = bool(globals().get("DEFORMER_INPUT_TORCH", True))

# ---- DeFormer's 12 stems, in the card's documented output order ----------
DEFORMER_STEMS = ['drums', 'bass', 'vocals', 'piano', 'ac_guitar', 'e_guitar',
                  'wind', 'pitched_perc', 'keys', 'sitar', 'sfx', 'strings']

# ---- PROVISIONAL 12 -> 6 map (target order == htdemucs STEMS order) -------
# Freeze/adjust after the smoke run confirms DeFormer's real source names.
# Rationale: guitar = both guitars; piano = piano + keys/organ/synth-keys;
# other = every remaining melodic/textural stem incl. tuned (pitched) percussion.
STEM_MAP = {
    'drums':  ['drums'],
    'bass':   ['bass'],
    'other':  ['wind', 'pitched_perc', 'sitar', 'sfx', 'strings'],
    'vocals': ['vocals'],
    'guitar': ['ac_guitar', 'e_guitar'],
    'piano':  ['piano', 'keys'],
}
TARGET_STEMS = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']   # == stem_features_v2.STEMS

# ---- one-time model load --------------------------------------------------
_SEP = None
_PROBED = False


def _load():
    global _SEP
    if _SEP is not None:
        return _SEP
    from huggingface_hub import hf_hub_download
    from deformer import Separator, load_model          # provided by the DeFormer repo install
    ckpt = hf_hub_download(DEFORMER_REPO, DEFORMER_CKPT)
    _SEP = Separator(load_model(ckpt, device=DEFORMER_DEVICE))
    print(f">> DeFormer loaded: {DEFORMER_CKPT} on {DEFORMER_DEVICE} "
          f"(target {len(TARGET_STEMS)} stems: {TARGET_STEMS})")
    return _SEP


# ---- adapters around the two card-unspecified details --------------------
def _prep_input(mix):
    """mix: (2,N) float ndarray @ TARGET_SR -> whatever separator.separate wants."""
    x = np.ascontiguousarray(np.asarray(mix, dtype=np.float32))
    if x.ndim == 1:
        x = np.stack([x, x], 0)
    if DEFORMER_INPUT_TORCH:
        if torch is None:
            raise RuntimeError("DEFORMER_INPUT_TORCH=True but torch is unavailable.")
        return torch.from_numpy(x)                      # (2, N) float32
    return x


def _stem_to_2xN(stem, n):
    """Normalize one returned stem to a (2, N) float32 ndarray, trimmed/padded to n.
    Handles torch tensors and ndarrays of shape (N,), (C,N), or (1,C,N)."""
    if torch is not None and isinstance(stem, torch.Tensor):
        stem = stem.detach().to("cpu").float().numpy()
    stem = np.asarray(stem, dtype=np.float32)
    while stem.ndim > 2 and stem.shape[0] == 1:         # drop leading batch dims
        stem = stem[0]
    if stem.ndim == 1:                                  # mono -> duplicate to stereo
        stem = np.stack([stem, stem], 0)
    if stem.ndim == 2 and stem.shape[0] > 2:            # (N, C) -> (C, N)
        stem = stem.T
    if stem.shape[0] == 1:
        stem = np.vstack([stem, stem])
    elif stem.shape[0] > 2:
        stem = stem[:2]
    # length-align to the mix so downstream stacking/cross-features line up
    m = stem.shape[1]
    if m > n:
        stem = stem[:, :n]
    elif m < n:
        stem = np.pad(stem, ((0, 0), (0, n - m)))
    return np.ascontiguousarray(stem, dtype=np.float32)


def _probe(stems):
    """Print the real types/shapes once so the [FREEZE] flags can be set."""
    global _PROBED
    if _PROBED:
        return
    _PROBED = True
    keys = list(stems.keys())
    print(">> DeFormer probe (freeze these in deformer_separate.py):")
    print("   returned type :", type(stems).__name__, "| n_stems:", len(keys))
    print("   stem names    :", keys)
    k0 = keys[0]
    s0 = stems[k0]
    shp = tuple(s0.shape) if hasattr(s0, "shape") else "?"
    print(f"   stem[{k0!r}]   : type={type(s0).__name__} shape={shp}")
    missing = [s for s in DEFORMER_STEMS if s not in stems]
    extra = [s for s in keys if s not in DEFORMER_STEMS]
    if missing or extra:
        print("   !! name mismatch vs DEFORMER_STEMS -> update STEM_MAP. "
              f"missing={missing} extra={extra}")
    need = {s for group in STEM_MAP.values() for s in group}
    unmapped = [s for s in keys if s not in need]
    if unmapped:
        print("   !! stems not referenced by STEM_MAP (dropped):", unmapped)


# ---- the drop-in separator ------------------------------------------------
def separate(mix):
    """mix: (2,N) ndarray @ TARGET_SR  ->  (6,2,N) float32 ndarray @ TARGET_SR,
    in TARGET_STEMS / htdemucs order. Same contract as stem_features_v2.separate."""
    sep = _load()
    n = int(np.asarray(mix).shape[-1])
    with (torch.no_grad() if torch is not None else _nullctx()):
        stems = sep.separate(_prep_input(mix), TARGET_SR)       # dict {name: waveform}
    if not isinstance(stems, dict):
        raise TypeError(f"Expected separator.separate() to return a dict; got {type(stems)}. "
                        "Inspect its API and adapt deformer_separate.separate().")
    _probe(stems)
    # resolve each returned stem to (2,N)
    by_name = {name: _stem_to_2xN(wav, n) for name, wav in stems.items()}
    out = np.zeros((len(TARGET_STEMS), 2, n), dtype=np.float32)
    for ti, tgt in enumerate(TARGET_STEMS):
        for src in STEM_MAP[tgt]:
            if src in by_name:
                out[ti] += by_name[src]                         # sum grouped stems
    return out                                                  # (6,2,N) @ TARGET_SR


class _nullctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False
