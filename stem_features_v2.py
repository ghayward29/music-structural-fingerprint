# Per-instrument structural feature extractor (Demucs 6-stem -> structural features)
# For each song: separate into 6 stems, and for each stem compute activity +
# self-similarity-matrix structure features, plus cross-stem arrangement features.
# Config via notebook globals: N_PER_CLASS (per class), SAVE (bool). Defaults 50 / True.
import os, glob, time, random, subprocess, shutil, tempfile
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, torch

try:
    import demucs  # noqa
except Exception:
    subprocess.run("pip install -q demucs", shell=True, check=True)
    import demucs  # noqa
import librosa
from demucs.pretrained import get_model
from demucs.apply import apply_model

ROOT = "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)"
BASE = ROOT + "/StructuralPrint"
REAL_DIR = BASE + "/data/sonics_real"             # human, label 0
FAKE_DIR = BASE + "/data/sonics_fake/fake_songs"  # AI,    label 1

FEAT_SR = 22050
HOP = 512
CHROMA_HOP = 2048   # coarser hop for the (expensive) chroma/mfcc used in the SSM
FRAME = 2048
K = 128             # fixed SSM size
CLIP_SECS = int(os.environ.get("SP_CLIP_SECS", "120"))   # central clip analyzed per song (SP_CLIP_SECS to override)
STEMS = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']
DRUM_STEMS = {'drums'}
PER_STEM_FEATS = ['activity_fraction', 'rms_mean_norm', 'env_cv', 'n_entrances_per_min',
                  'rep_mean', 'rep_lag_peak', 'n_segments_per_min', 'ssm_std']
CROSS_FEATS = ['arr_sync', 'n_active_mean', 'n_active_std', 'arrangement_entropy']

_DEV = "cuda" if torch.cuda.is_available() else "cpu"
if "_MODEL" not in globals():
    _MODEL = get_model("htdemucs_6s"); _MODEL.to(_DEV).eval()
    print("Demucs loaded on", _DEV, "| stems:", list(_MODEL.sources))
_SR = _MODEL.samplerate  # 44100


def load_mix(path, clip_secs=CLIP_SECS):
    # Copy off the Drive FUSE mount to local disk first (one sequential read),
    # which is faster and far more robust than decoding over FUSE. Retry on timeout.
    local = os.path.join(tempfile.gettempdir(), "_structprint_cur_mix" + (os.path.splitext(path)[1] or ".mp3"))
    err = None
    for _ in range(3):
        try:
            shutil.copyfile(path, local)
            err = None
            break
        except Exception as e:
            err = e
            time.sleep(2)
    if err is not None:
        raise err
    try:
        y, _ = librosa.load(local, sr=_SR, mono=False)
    finally:
        try:
            os.remove(local)
        except Exception:
            pass
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    elif y.shape[0] > 2:
        y = y[:2]
    n = y.shape[1]; seg = int(clip_secs * _SR)
    if n > seg:
        st = (n - seg) // 2
        y = y[:, st:st + seg]
    return np.ascontiguousarray(y)  # (2,N) @44100


def separate(mix):
    wav = torch.from_numpy(mix).float()
    ref = wav.mean(0)
    wav_n = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        src = apply_model(_MODEL, wav_n[None].to(_DEV), split=True, overlap=0.25,
                          progress=False, device=_DEV)[0]
    src = src * ref.std() + ref.mean()
    return src.cpu().numpy()  # (6,2,N) @44100


def to_mono_feat(stereo):          # (2,N)@44100 -> mono @FEAT_SR
    m = stereo.mean(0)
    if _SR != FEAT_SR:
        m = librosa.resample(m, orig_sr=_SR, target_sr=FEAT_SR)
    return m.astype(np.float32)


def rms_env(mono):
    return librosa.feature.rms(y=mono, frame_length=FRAME, hop_length=HOP)[0]


def min_run_smooth(active, min_len):
    out = active.astype(bool).copy(); n = len(out)
    i = 0                                   # drop short active runs
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_len:
                out[i:j] = False
            i = j
        else:
            i += 1
    i = 0                                   # fill short internal gaps
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if (j - i) < min_len and i > 0 and j < n:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def fixed_cols(feat, k=K):         # (D,T) -> (D,k)
    D, T = feat.shape
    if T == 0:
        return np.zeros((D, k), dtype=feat.dtype)
    if T < k:
        idx = np.linspace(0, T - 1, k).round().astype(int)
        return feat[:, idx]
    bins = np.array_split(np.arange(T), k)
    return np.stack([feat[:, b].mean(1) for b in bins], axis=1)


def ssm(feat):
    f = feat.astype(np.float64)
    fn = f / (np.linalg.norm(f, axis=0, keepdims=True) + 1e-9)
    return np.clip(fn.T @ fn, -1, 1)


def checkerboard(L):
    r = np.arange(-L, L)
    x, y = np.meshgrid(r, r)
    g = np.exp(-0.5 * ((x / (L / 2.0)) ** 2 + (y / (L / 2.0)) ** 2))
    return np.sign(x) * np.sign(y) * g


def ssm_novelty(S, L=16):
    N = S.shape[0]; ker = checkerboard(L); P = np.pad(S, L, mode='edge')
    nov = np.empty(N)
    for i in range(N):
        nov[i] = (ker * P[i:i + 2 * L, i:i + 2 * L]).sum()
    nov = np.maximum(nov, 0)
    if nov.max() > 0:
        nov /= nov.max()
    return nov


def lag_peak(S):
    N = S.shape[0]; lo = max(2, N // 16); hi = max(lo + 1, N // 2)
    best = 0.0
    for l in range(lo, hi):
        d = np.diagonal(S, offset=l)
        if d.size:
            best = max(best, float(d.mean()))
    return best


def offdiag_mean(S, band=2):
    N = S.shape[0]
    mask = np.abs(np.subtract.outer(np.arange(N), np.arange(N))) > band
    return float(S[mask].mean()) if mask.any() else 0.0


def stem_features(mono, is_drum, mix_rms):
    out = {}
    env = rms_env(mono)
    env_n = env / (mix_rms + 1e-9)
    T = len(env_n)
    dur_min = max(1e-6, (len(mono) / FEAT_SR) / 60.0)
    active = env_n > 0.05
    active = min_run_smooth(active, min_len=max(1, int(0.5 * FEAT_SR / HOP)))
    out['activity_fraction'] = float(active.mean()) if T else 0.0
    out['rms_mean_norm'] = float(env_n.mean()) if T else 0.0
    out['env_cv'] = float(env_n.std() / (env_n.mean() + 1e-9)) if T else 0.0
    rises = int(np.sum((~active[:-1]) & (active[1:]))) if T > 1 else 0
    out['n_entrances_per_min'] = rises / dur_min
    if out['rms_mean_norm'] < 1e-3 or out['activity_fraction'] < 0.02:
        out['rep_mean'] = 0.0; out['rep_lag_peak'] = 0.0
        out['n_segments_per_min'] = 0.0; out['ssm_std'] = 0.0
    else:
        if is_drum:
            feat = librosa.feature.mfcc(y=mono, sr=FEAT_SR, n_mfcc=20, hop_length=CHROMA_HOP)[1:14]
        else:
            feat = librosa.feature.chroma_cens(y=mono, sr=FEAT_SR, hop_length=CHROMA_HOP)
        S = ssm(fixed_cols(feat, K))
        out['rep_mean'] = offdiag_mean(S)
        out['rep_lag_peak'] = lag_peak(S)
        nov = ssm_novelty(S, L=16)
        pk = librosa.util.peak_pick(nov, pre_max=5, post_max=5, pre_avg=5,
                                    post_avg=5, delta=0.1, wait=8)
        out['n_segments_per_min'] = len(pk) / dur_min
        out['ssm_std'] = float(S.std())
    return out, env_n, active


def cross_features(envs, actives):
    T = min(len(e) for e in envs)
    E = np.stack([e[:T] for e in envs], 0)
    A = np.stack([a[:T] for a in actives], 0).astype(int)
    cors = []
    for i in range(6):
        for j in range(i + 1, 6):
            if E[i].std() > 1e-9 and E[j].std() > 1e-9:
                cors.append(np.corrcoef(E[i], E[j])[0, 1])
    nact = A.sum(0)
    codes = (A * (2 ** np.arange(6)[:, None])).sum(0)
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return {'arr_sync': float(np.mean(cors)) if cors else 0.0,
            'n_active_mean': float(nact.mean()),
            'n_active_std': float(nact.std()),
            'arrangement_entropy': float(-(p * np.log(p + 1e-12)).sum())}


def song_features(path):
    mix = load_mix(path)
    src = separate(mix)
    mix_mono = to_mono_feat(mix)
    mix_rms = float(np.sqrt(np.mean(mix_mono ** 2))) + 1e-9
    vec = []; names = []; envs = []; actives = []
    for i, name in enumerate(STEMS):
        mono = to_mono_feat(src[i])
        feats, env_n, active = stem_features(mono, name in DRUM_STEMS, mix_rms)
        for fk in PER_STEM_FEATS:
            vec.append(feats[fk]); names.append("%s__%s" % (name, fk))
        envs.append(env_n); actives.append(active)
    cf = cross_features(envs, actives)
    for ck in CROSS_FEATS:
        vec.append(cf[ck]); names.append(ck)
    v = np.nan_to_num(np.array(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return v, names


def list_fake():
    # The fake_songs/ dir has ~49k files; globbing it over Drive FUSE times out.
    # Get exact filenames from fake_songs.csv instead (they omit the .mp3 ext).
    import pandas as pd
    csv = BASE + "/data/sonics_fake/fake_songs.csv"
    fn = pd.read_csv(csv, usecols=["filename"])["filename"].dropna().astype(str).tolist()
    return [FAKE_DIR + "/" + f + ".mp3" for f in fn]


def run(n_per_class, save):
    rng = random.Random(42)
    real = sorted(glob.glob(REAL_DIR + "/*.mp3"))
    fake = sorted(list_fake())
    print("available: real(human)=%d  fake(AI)=%d" % (len(real), len(fake)))
    rsel = rng.sample(real, min(n_per_class, len(real)))
    fsel = rng.sample(fake, min(n_per_class, len(fake)))
    items = [(p, 0) for p in rsel] + [(p, 1) for p in fsel]
    rng.shuffle(items)
    X = []; y = []; paths = []; names = None; t0 = time.time(); fails = 0
    for k, (p, lab) in enumerate(items):
        try:
            v, nm = song_features(p)
            X.append(v); y.append(lab); paths.append(os.path.basename(p)); names = nm
            if (k + 1) % 10 == 0 or k == 0:
                print("  [%d/%d] %.0fs elapsed" % (k + 1, len(items), time.time() - t0))
        except Exception as e:
            fails += 1
            print("  FAIL", os.path.basename(p), type(e).__name__, str(e)[:140])
    X = np.array(X, dtype=np.float32); y = np.array(y, dtype=np.int64)
    print("done: X", X.shape, "y", y.shape, "| fails", fails,
          "| %.0fs (%.1fs/song)" % (time.time() - t0, (time.time() - t0) / max(1, len(X))))
    if len(X) and not save:  # test mode: show one feature vector
        print("\n-- feature vector (first song, label=%d) --" % y[0])
        for nm, val in zip(names, X[0]):
            print("  %-26s %10.4f" % (nm, val))
    if save and len(X):
        outp = BASE + "/features/perstem_demucs_%dp.npz" % n_per_class
        np.savez_compressed(outp, X=X, y=y, names=np.array(names), paths=np.array(paths))
        print("saved ->", outp)
    return X, y, names


N_PER_CLASS = globals().get("N_PER_CLASS", 50)
SAVE = globals().get("SAVE", True)
_X, _y, _names = run(N_PER_CLASS, SAVE)
print("DONE")
