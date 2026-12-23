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
OUT_NPZ          = globals().get("OUT_NPZ", BASE + "/features/echoes_perstem.npz")
ECHOES_REPO      = globals().get("ECHOES_REPO", "Octavian97/Echoes")
ECHOES_DIR       = globals().get("ECHOES_DIR", "/content/echoes")   # local cache; NOT Drive (avoid syncing 8.6 GB)
MAX_PER_PROVIDER = globals().get("MAX_PER_PROVIDER", None)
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
    if not human and MAX_PER_PROVIDER:
        counts[label] = counts.get(label, 0) + 1
        if counts[label] > MAX_PER_PROVIDER:
            continue
    records.append((ap, label, 0 if human else 1))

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

# ---- 4) extract over the corpus ------------------------------------------
X, y, gen, paths = [], [], [], []
feat_names = None
t0, fails = time.time(), 0
for i, (ap, label, lab) in enumerate(records):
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
    X.append(vec); y.append(lab); gen.append(label); paths.append(ap)
    if (i + 1) % 25 == 0:
        print(f"   {i+1}/{len(records)}  {(time.time()-t0)/(i+1):.1f}s/track  fails={fails}")

X = np.vstack(X).astype(np.float32)
y = np.asarray(y, np.int8)
gen = np.asarray(gen)
paths = np.asarray(paths)
if feat_names is None:
    feat_names = [f"f{j}" for j in range(X.shape[1])]
feat_names = np.asarray(feat_names)

np.savez_compressed(OUT_NPZ, X=X, y=y, gen=gen, feat_names=feat_names, paths=paths)
print(f">> saved {OUT_NPZ}")
print(f"   X={X.shape}  AI={int((y==1).sum())}  human={int((y==0).sum())}  fails={fails}")
print("   per-provider:", {p: int((gen == p).sum()) for p in sorted(set(gen))})
