# echoes_humans_append.py
# ---------------------------------------------------------------------------
# Append DeFormer-separated HUMAN (label-0) features to an existing AI-only
# checkpoint, producing a complete npz for the LOPO A/B.
#
# Used to finish a subsample pilot that was stopped after the AI tracks but
# before the human negatives (echoes_extract.py processes all AI first, humans
# last, so an interrupted run can hold AI rows with zero humans -- which the LOPO
# scorer cannot use, since it needs humans as the negative class).
#
# Reuses the SAME song_features + DeFormer (Design A) setup as echoes_extract.py,
# so the human rows are feature-compatible with the AI rows already extracted
# (same 52 columns, same canonical order, same separator + checkpoint).
#
# Colab usage (set globals first, then exec):
#   os.environ["SP_CLIP_SECS"] = "30"   # MUST match the AI run's clip length
#   BASE        = "/content/drive/MyDrive/.../StructuralPrint"
#   PARTIAL_NPZ = BASE + "/features/echoes_perstem_deformer_p100.npz.partial.npz"
#   OUT_NPZ     = BASE + "/features/echoes_perstem_deformer_p100.npz"
#   HUMAN_DIR   = "/content/human_fma"
#   DEFORMER_CKPT = "deformer_s.pt"
#   exec(open(BASE + "/code/echoes_humans_append.py").read())
#
# Output -> OUT_NPZ   (AI rows from PARTIAL_NPZ + newly extracted human rows)
# ---------------------------------------------------------------------------

import os, glob, time
import numpy as np

# ---- config (override via globals before exec) ---------------------------
BASE          = globals().get("BASE", "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)/StructuralPrint")
CODE_DIR      = globals().get("CODE_DIR", BASE + "/code")
PARTIAL_NPZ   = globals().get("PARTIAL_NPZ", BASE + "/features/echoes_perstem_deformer_p100.npz.partial.npz")
OUT_NPZ       = globals().get("OUT_NPZ", BASE + "/features/echoes_perstem_deformer_p100.npz")
HUMAN_DIR     = globals().get("HUMAN_DIR", "/content/human_fma")
CKPT_NPZ      = globals().get("CKPT_NPZ", OUT_NPZ + ".humans.partial.npz")
CHECKPOINT_EVERY = globals().get("CHECKPOINT_EVERY", 50)
STEM_SRC      = globals().get("STEM_SRC", CODE_DIR + "/stem_features_v2.py")
DEFORMER_SRC  = globals().get("DEFORMER_SRC", CODE_DIR + "/deformer_separate.py")
DEFORMER_CKPT = globals().get("DEFORMER_CKPT", "deformer_s.pt")

os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)

# ---- feature extractor (same head-exec trick as echoes_extract.py) --------
# stem_features_v2.py's TAIL runs a full extraction on import; exec only its HEAD
# (defs + the one-time Demucs model load) to get song_features() without a run.
with open(STEM_SRC) as _f:
    _src = _f.read()
_MARKER = "\nN_PER_CLASS = globals()"
_ns = {}
if _MARKER in _src:
    exec(compile(_src.split(_MARKER)[0], STEM_SRC, "exec"), _ns)
else:
    print(">> WARN: driver marker not found in stem_features_v2.py; exec'ing full module with N_PER_CLASS=0, SAVE=False")
    _ns.update({"N_PER_CLASS": 0, "SAVE": False})
    exec(compile(_src, STEM_SRC, "exec"), _ns)
assert "song_features" in _ns, "song_features() not found in stem_features_v2.py -- check STEM_SRC path."
song_features = _ns["song_features"]
print(">> extractor: song_features() reused from", STEM_SRC)

# ---- DeFormer separator swap (Design A) -----------------------------------
# Identical to echoes_extract.py so the human features match the AI features.
_dns = {"TARGET_SR": _ns.get("_SR", 44100), "DEFORMER_CKPT": DEFORMER_CKPT}
for _k in ("DEFORMER_REPO", "DEFORMER_DEVICE", "DEFORMER_INPUT_TORCH"):
    if _k in globals():
        _dns[_k] = globals()[_k]
with open(DEFORMER_SRC) as _df:
    exec(compile(_df.read(), DEFORMER_SRC, "exec"), _dns)
_ns["separate"] = _dns["separate"]
print(">> separator: DeFormer via", DEFORMER_SRC, "| ckpt", DEFORMER_CKPT)

# ---- seed from the existing AI checkpoint (or resume this humans pass) -----
def _load(npz):
    d = np.load(npz, allow_pickle=True)
    return ([row for row in d["X"]], d["y"].tolist(), d["gen"].tolist(),
            d["paths"].tolist(), list(d["feat_names"]))

if os.path.exists(CKPT_NPZ):                        # resume an interrupted humans pass
    X, y, gen, paths, feat_names = _load(CKPT_NPZ)
    print(f">> resuming humans pass from {CKPT_NPZ}")
else:
    assert os.path.exists(PARTIAL_NPZ), f"AI checkpoint not found: {PARTIAL_NPZ}"
    X, y, gen, paths, feat_names = _load(PARTIAL_NPZ)
done = set(paths)
_ya = np.asarray(y)
print(f">> seeded {len(paths)} tracks "
      f"(AI={int((_ya == 1).sum())}, human={int((_ya == 0).sum())}); "
      f"feat_names={len(feat_names)}")
assert feat_names, "seed checkpoint has no feat_names -- cannot align human features."

def _save_npz(path):
    """Atomic save (tmp then os.replace) so a crash mid-write can't corrupt it."""
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        X=np.vstack(X).astype(np.float32),
        y=np.asarray(y, np.int8),
        gen=np.asarray(gen),
        feat_names=np.asarray(feat_names),
        paths=np.asarray(paths))
    os.replace(tmp, path)

# ---- extract human negatives ----------------------------------------------
exts = ("*.mp3", "*.wav", "*.flac", "*.m4a", "*.ogg")
hfiles = sorted(p for e in exts
                for p in glob.glob(os.path.join(HUMAN_DIR, "**", e), recursive=True))
print(f">> {len(hfiles)} human files in {HUMAN_DIR}")
assert hfiles, f"no human audio found under {HUMAN_DIR}"

t0, fails, n_proc = time.time(), 0, 0
for ap in hfiles:
    if ap in done:                                  # already extracted on a prior run
        continue
    try:
        vec, names = song_features(ap)
        vec = np.asarray(vec, np.float32)
        names = list(names)
    except Exception as e:
        fails += 1
        if fails <= 5:
            print("   fail", os.path.basename(ap), repr(e))
        continue
    if names != feat_names:                          # reorder to the AI canonical order
        vec = vec[[names.index(n) for n in feat_names]]
    X.append(vec); y.append(0); gen.append("human"); paths.append(ap); done.add(ap)
    n_proc += 1
    if n_proc % 25 == 0:
        print(f"   {n_proc}/{len(hfiles)}  {(time.time() - t0) / n_proc:.1f}s/track  fails={fails}")
    if n_proc % CHECKPOINT_EVERY == 0:
        _save_npz(CKPT_NPZ)
        print(f"   [checkpoint] {len(paths)} total -> {CKPT_NPZ}")

# ---- final save ------------------------------------------------------------
Xf = np.vstack(X).astype(np.float32)
tmp = OUT_NPZ + ".tmp.npz"
np.savez_compressed(tmp, X=Xf, y=np.asarray(y, np.int8), gen=np.asarray(gen),
                    feat_names=np.asarray(feat_names), paths=np.asarray(paths))
os.replace(tmp, OUT_NPZ)
if os.path.exists(CKPT_NPZ):                         # finished cleanly; drop the partial
    try:
        os.remove(CKPT_NPZ)
    except OSError:
        pass
_yf = np.asarray(y)
print(f">> saved {OUT_NPZ}")
print(f"   X={Xf.shape}  AI={int((_yf == 1).sum())}  human={int((_yf == 0).sum())}  fails={fails}")
print("   per-provider:", {p: int((np.asarray(gen) == p).sum()) for p in sorted(set(gen))})
