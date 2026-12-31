# echoes_extract.py
# ---------------------------------------------------------------------------
# Download the Echoes deepfake-music dataset and extract StructuralPrint
# per-stem features (Demucs htdemucs_6s -> ~52 per-instrument features) for
# every track, tagging each row with its generator/provider so a
# leave-one-provider-out (LOPO) cross-generator test can be run downstream
# (see echoes_lopo.py).
#
# Reuses your EXISTING extractor in code/stem_features_v2.py -- it does NOT
# re-implement feature computation. The only thing you may need to confirm is
# the extractor's function name (see "feature extractor" section below).
#
# Colab usage (set any globals to override FIRST, then exec):
#   BASE = "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)/StructuralPrint"
#   MAX_PER_PROVIDER = 300            # cap AI tracks per provider (None = all)
#   exec(open(BASE + "/code/echoes_extract.py").read())
#
# Output -> features/echoes_perstem.npz
#   X          float32 [N, F]    per-stem feature matrix
#   y          int8    [N]       1 = AI, 0 = human (bona-fide)
#   gen        <U32    [N]       provider name ('human' for bona-fide rows)
#   feat_names <U64    [F]       feature column names (canonical order)
#   paths      <U256   [N]       source audio path (debugging)
# ---------------------------------------------------------------------------

import os, sys, glob, time, csv
import numpy as np

# ---- config (override via globals before exec) ---------------------------
BASE             = globals().get("BASE", "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)/StructuralPrint")
CODE_DIR         = globals().get("CODE_DIR", BASE + "/code")
# separator backend: "demucs" (htdemucs_6s, production/MIT) or "deformer"
# (12-stem, research/CC-BY-NC; see docs/DEFORMER_AB_PLAN.md). DeFormer is mapped
# down to the same 6 stems in src/deformer_separate.py (Design A), so the
# features and the LOPO harness are identical and only the separator varies.
SEPARATOR        = globals().get("SEPARATOR", "demucs")
DEFORMER_SRC     = globals().get("DEFORMER_SRC", CODE_DIR + "/deformer_separate.py")
# default output keeps the two runs side by side (…_deformer.npz for DeFormer)
_DEF_OUT         = BASE + ("/features/echoes_perstem_deformer.npz" if SEPARATOR == "deformer"
                           else "/features/echoes_perstem.npz")
OUT_NPZ          = globals().get("OUT_NPZ", _DEF_OUT)
ECHOES_REPO      = globals().get("ECHOES_REPO", "Octavian97/Echoes")
ECHOES_DIR       = globals().get("ECHOES_DIR", "/content/echoes")   # local cache; NOT Drive (avoid syncing 8.6 GB)
MAX_PER_PROVIDER = globals().get("MAX_PER_PROVIDER", None)
MAX_HUMAN        = globals().get("MAX_HUMAN", None)   # cap human tracks too (None = all)
HUMAN_DIR        = globals().get("HUMAN_DIR", None)   # folder of human/bona-fide audio -> label 0 (Echoes ships AI only)
# checkpoint / resume: features are saved every CHECKPOINT_EVERY tracks so a
# dropped Colab runtime can be resumed instead of restarted from scratch.
CKPT_NPZ         = globals().get("CKPT_NPZ", OUT_NPZ + ".partial.npz")
CHECKPOINT_EVERY = globals().get("CHECKPOINT_EVERY", 50)
# manifest column overrides (auto-detected if left None)
COL_PATH         = globals().get("COL_PATH", None)
COL_GEN          = globals().get("COL_GEN", None)
COL_LABEL        = globals().get("COL_LABEL", None)   # optional explicit real/fake column
HUMAN_TOKENS     = set(t.lower() for t in globals().get("HUMAN_TOKENS",
                      ["human", "bonafide", "bona-fide", "real", "fma", "genuine", "reference"]))

os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)

# ---- 1) download Echoes (idempotent, cached) -----------------------------
try:
    from huggingface_hub import snapshot_download
except Exception:
    print(">> installing huggingface_hub ...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import snapshot_download

print(">> downloading Echoes (~8.6 GB, cached) ...")
local = snapshot_download(repo_id=ECHOES_REPO, repo_type="dataset", local_dir=ECHOES_DIR)
print("   at", local)

# Echoes ships as a single Echoes.zip (manifest + audio inside). Extract once
# (cached) and descend into its single top-level folder, so the loose-file
# logic below works. Harmless on an already-unzipped layout.
import zipfile
_zips = glob.glob(os.path.join(local, "*.zip"))
if _zips and not glob.glob(os.path.join(local, "**", "*.csv"), recursive=True):
    _ex = os.path.join(ECHOES_DIR, "_extracted")
    if not (os.path.isdir(_ex) and os.listdir(_ex)):
        os.makedirs(_ex, exist_ok=True)
        print(f">> extracting {os.path.basename(_zips[0])} -> {_ex} (one time) ...")
        with zipfile.ZipFile(_zips[0]) as _zf:
            _zf.extractall(_ex)
    _tops = [os.path.join(_ex, d) for d in os.listdir(_ex) if not d.startswith(".")]
    local = _tops[0] if len(_tops) == 1 and os.path.isdir(_tops[0]) else _ex
    print(">> dataset root:", local)

# ---- 2) load + parse the manifest ----------------------------------------
man = None
for c in ["dataset_manifest.csv", "manifest.csv", "metadata.csv"]:
    p = os.path.join(local, c)
    if os.path.exists(p):
        man = p
        break
if man is None:
    hits = glob.glob(os.path.join(local, "**", "*.csv"), recursive=True)
    man = hits[0] if hits else None
assert man, "No manifest CSV found in the Echoes download."
print(">> manifest:", man)

with open(man, newline="") as f:
    rows = list(csv.DictReader(f))
assert rows, "Manifest is empty."
cols = list(rows[0].keys())
print("   columns:", cols)

def _pick(cands):
    for c in cols:                       # exact (case-insensitive) match first
        if c.lower() in cands:
            return c
    for c in cols:                       # then substring match
        if any(k in c.lower() for k in cands):
            return c
    return None

COL_PATH = COL_PATH or _pick({"path", "filepath", "file", "filename", "audio", "audio_path"})
COL_GEN  = COL_GEN  or _pick({"generator", "provider", "model", "source", "system", "class", "label"})
assert COL_PATH and COL_GEN, (
    f"Could not auto-detect path/generator columns from {cols}. "
    "Set COL_PATH / COL_GEN (and optionally COL_LABEL) as globals before exec.")
print(f"   using path='{COL_PATH}', generator='{COL_GEN}'" + (f", label='{COL_LABEL}'" if COL_LABEL else ""))

def _is_human(provider_value, row):
    if COL_LABEL and COL_LABEL in row:
        v = str(row[COL_LABEL]).strip().lower()
        if v in {"0", "real", "human", "bonafide", "bona-fide", "genuine", "false", "no"}:
            return True
        if v in {"1", "ai", "fake", "generated", "true", "yes"}:
            return False
    return str(provider_value).strip().lower() in HUMAN_TOKENS

records, counts = [], {}
for r in rows:
    rel = r[COL_PATH]
    gen = str(r[COL_GEN]).strip()
    ap = rel if os.path.isabs(rel) else os.path.join(local, rel)
    if not os.path.exists(ap):                       # fall back to locate by basename
        cand = glob.glob(os.path.join(local, "**", os.path.basename(rel)), recursive=True)
        if not cand:
            continue
        ap = cand[0]
    human = _is_human(gen, r)
    label = "human" if human else gen
    cap = MAX_HUMAN if human else MAX_PER_PROVIDER
    if cap:
        counts[label] = counts.get(label, 0) + 1
        if counts[label] > cap:
            continue
    records.append((ap, label, 0 if human else 1))

# ---- 2b) external human/bona-fide audio -> label 0 (Echoes has no humans) --
if HUMAN_DIR:
    exts = ("*.mp3", "*.wav", "*.flac", "*.m4a", "*.ogg")
    hfiles = sorted(p for e in exts
                    for p in glob.glob(os.path.join(HUMAN_DIR, "**", e), recursive=True))
    added = 0
    for ap in hfiles:
        if MAX_HUMAN:
            counts["human"] = counts.get("human", 0) + 1
            if counts["human"] > MAX_HUMAN:
                break
        records.append((ap, "human", 0)); added += 1
    print(f">> added {added} human tracks from {HUMAN_DIR}")

provs = sorted({l for _, l, _ in records})
print(f">> {len(records)} tracks | providers: {provs}")

# ---- 3) feature extractor (reuse StructuralPrint's song_features) ----
# stem_features_v2.py is a notebook-exec script: its TAIL calls run() (a full
# SONICS extraction) on load. So we exec only its HEAD -- the function defs and
# the one-time Demucs htdemucs_6s model load -- dropping that driver, to get
# song_features(path) -> (vec[52], names[52]) without launching a stray run.
STEM_SRC = globals().get("STEM_SRC", CODE_DIR + "/stem_features_v2.py")
with open(STEM_SRC) as _f:
    _src = _f.read()
_MARKER = "\nN_PER_CLASS = globals()"          # start of the notebook driver block
_ns = {}
if _MARKER in _src:
    _head = _src.split(_MARKER)[0]
    exec(compile(_head, STEM_SRC, "exec"), _ns)
else:                                          # fallback: run the full module but neutralize the driver
    print(">> WARN: driver marker not found in stem_features_v2.py; exec'ing full module with N_PER_CLASS=0, SAVE=False")
    _ns.update({"N_PER_CLASS": 0, "SAVE": False})
    exec(compile(_src, STEM_SRC, "exec"), _ns)
assert "song_features" in _ns, "song_features() not found in stem_features_v2.py -- check STEM_SRC path."
song_features = _ns["song_features"]
print(">> extractor: song_features() reused from", STEM_SRC)

# ---- 3b) optional separator swap: DeFormer (Design A) --------------------
# song_features() resolves `separate` and `_SR` from its own module globals
# (_ns), so monkeypatching _ns["separate"] redirects it to DeFormer without
# touching the feature code. htdemucs still loads above (tiny) and sets _SR;
# DeFormer uses the same 44100 contract. See src/deformer_separate.py.
if SEPARATOR == "deformer":
    _dns = {"TARGET_SR": _ns.get("_SR", 44100),
            "DEFORMER_CKPT": globals().get("DEFORMER_CKPT", "deformer_s.pt")}
    for _k in ("DEFORMER_REPO", "DEFORMER_DEVICE", "DEFORMER_INPUT_TORCH"):
        if _k in globals():
            _dns[_k] = globals()[_k]
    with open(DEFORMER_SRC) as _df:
        exec(compile(_df.read(), DEFORMER_SRC, "exec"), _dns)
    _ns["separate"] = _dns["separate"]      # song_features() now separates with DeFormer
    print(">> separator: DeFormer via", DEFORMER_SRC, "| ckpt", _dns["DEFORMER_CKPT"])
else:
    print(">> separator: Demucs htdemucs_6s (default)")

# ---- 4) extract over the corpus (with checkpoint / resume) ---------------
def _save_npz(path, X, y, gen, paths, feat_names):
    """Atomic save (write tmp, then os.replace) so a crash mid-write can't
    corrupt an existing checkpoint. The tmp name ends in .npz because
    np.savez_compressed appends .npz to any path that doesn't already end in it."""
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        X=(np.vstack(X).astype(np.float32) if len(X) else np.zeros((0, 0), np.float32)),
        y=np.asarray(y, np.int8),
        gen=np.asarray(gen),
        feat_names=np.asarray(feat_names if feat_names is not None else []),
        paths=np.asarray(paths))
    os.replace(tmp, path)

X, y, gen, paths = [], [], [], []
feat_names = None
done = set()                                   # source paths already extracted
if os.path.exists(CKPT_NPZ):
    try:
        ck = np.load(CKPT_NPZ, allow_pickle=True)
        X = [row for row in ck["X"]]
        y = ck["y"].tolist()
        gen = ck["gen"].tolist()
        paths = ck["paths"].tolist()
        fn = ck["feat_names"]
        feat_names = list(fn) if len(fn) else None
        done = set(paths)
        print(f">> resuming from checkpoint: {len(done)} tracks already done ({CKPT_NPZ})")
    except Exception as e:
        print(">> WARN: could not read checkpoint, starting fresh:", repr(e))
        X, y, gen, paths, feat_names, done = [], [], [], [], None, set()

t0, fails, n_proc = time.time(), 0, 0
for i, (ap, label, lab) in enumerate(records):
    if ap in done:                             # already extracted on a prior run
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
    if feat_names is None:
        feat_names = names
    elif names != feat_names:
        idx = [names.index(n) for n in feat_names]    # reorder to canonical
        vec = vec[idx]
    X.append(vec); y.append(lab); gen.append(label); paths.append(ap); done.add(ap)
    n_proc += 1
    if n_proc % 25 == 0:
        print(f"   {len(paths)}/{len(records)}  {(time.time()-t0)/n_proc:.1f}s/track  fails={fails}")
    if n_proc % CHECKPOINT_EVERY == 0:
        _save_npz(CKPT_NPZ, X, y, gen, paths, feat_names)
        print(f"   [checkpoint] {len(paths)} tracks saved -> {CKPT_NPZ}")

X = np.vstack(X).astype(np.float32)
y = np.asarray(y, np.int8)
gen = np.asarray(gen)
paths = np.asarray(paths)
if feat_names is None:
    feat_names = [f"f{j}" for j in range(X.shape[1])]
feat_names = np.asarray(feat_names)

tmp = OUT_NPZ + ".tmp.npz"       # .npz suffix: savez_compressed would append it otherwise
np.savez_compressed(tmp, X=X, y=y, gen=gen, feat_names=feat_names, paths=paths)
os.replace(tmp, OUT_NPZ)
if os.path.exists(CKPT_NPZ):                    # run finished cleanly; drop the partial
    try:
        os.remove(CKPT_NPZ)
    except OSError:
        pass
print(f">> saved {OUT_NPZ}")
print(f"   X={X.shape}  AI={int((y==1).sum())}  human={int((y==0).sum())}  fails={fails}")
print("   per-provider:", {p: int((gen == p).sum()) for p in sorted(set(gen))})
