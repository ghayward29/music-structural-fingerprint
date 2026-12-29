#!/usr/bin/env python3
# Extract per-stem features for the UNMATCHED FMA pool (humans only).
# Same hang-proof persistent-worker pattern as the AI run; 30s clips.
import os, glob, time, queue
import numpy as np
import multiprocessing as mp

PROJ     = "/Users/griffinhayward/Library/Mobile Documents/com~apple~CloudDocs/Knowledge/Work/Claude Projects/Structural Print"
STEM_SRC = PROJ + "/src/stem_features_v2.py"
POOL_DIR = "/Users/griffinhayward/echoes_data/human_fma_pool"
OUT      = "/Users/griffinhayward/echoes_data/echoes_pool_humans.npz"
CKPT     = OUT + ".partial.npz"
SKIP_LOG = "/Users/griffinhayward/echoes_data/skipped_pool.txt"

CLIP_SECS        = 30
TIMEOUT          = 150
CHECKPOINT_EVERY = 25


def build_records():
    hum = sorted(glob.glob(os.path.join(POOL_DIR, "*.mp3")))
    return [(ap, "human_pool", 0) for ap in hum]


def _worker(in_q, out_q):
    os.environ["SP_CLIP_SECS"] = str(CLIP_SECS)
    src = open(STEM_SRC).read().split("\nN_PER_CLASS = globals()")[0]
    ns = {}
    exec(compile(src, STEM_SRC, "exec"), ns)
    sf = ns["song_features"]
    out_q.put(("READY", None, None, None))
    while True:
        item = in_q.get()
        if item is None:
            break
        idx, path = item
        try:
            v, n = sf(path)
            out_q.put((idx, np.asarray(v, np.float32), list(n), None))
        except Exception as e:
            out_q.put((idx, None, None, repr(e)[:160]))


def _save(path, X, y, gen, paths, feat_names):
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp,
        X=(np.vstack(X).astype(np.float32) if len(X) else np.zeros((0, 0), np.float32)),
        y=np.asarray(y, np.int8), gen=np.asarray(gen),
        feat_names=np.asarray(feat_names if feat_names is not None else []),
        paths=np.asarray(paths))
    os.replace(tmp, path)


def main():
    ctx = mp.get_context("spawn")

    def start_worker():
        iq, oq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_worker, args=(iq, oq), daemon=True)
        p.start()
        oq.get(timeout=120)
        return p, iq, oq

    recs = build_records()
    X, y, gen, paths, feat_names, done = [], [], [], [], None, set()
    if os.path.exists(CKPT):
        d = np.load(CKPT, allow_pickle=True)
        X = [r for r in d["X"]]; y = d["y"].tolist(); gen = d["gen"].tolist()
        paths = d["paths"].tolist()
        fn = d["feat_names"]; feat_names = list(fn) if len(fn) else None
        done = set(paths)
        print(f">> resume: {len(done)} done", flush=True)
    todo = [(i, r) for i, r in enumerate(recs) if r[0] not in done]
    print(f">> pool records={len(recs)} | todo={len(todo)} | timeout={TIMEOUT}s", flush=True)

    p, iq, oq = start_worker()
    print(">> worker ready (Demucs loaded)", flush=True)
    t0 = time.time(); nproc = 0; fails = 0
    for (idx, rec) in todo:
        ap, lab_gen, lab = rec
        iq.put((idx, ap))
        try:
            ridx, v, n, err = oq.get(timeout=TIMEOUT)
        except queue.Empty:
            print(f"   TIMEOUT {os.path.basename(ap)} -> restart worker", flush=True)
            open(SKIP_LOG, "a").write(ap + "\ttimeout\n")
            try:
                p.terminate(); p.join(5)
            except Exception:
                pass
            p, iq, oq = start_worker()
            fails += 1
            continue
        if v is None:
            fails += 1
            open(SKIP_LOG, "a").write(ap + "\t" + str(err) + "\n")
            print("   FAIL", os.path.basename(ap), err, flush=True)
            continue
        if feat_names is None:
            feat_names = n
        elif n != feat_names:
            ix = [n.index(x) for x in feat_names]; v = v[ix]
        X.append(v); y.append(lab); gen.append(lab_gen); paths.append(ap)
        nproc += 1
        if nproc % 25 == 0:
            el = time.time() - t0
            print(f"   {len(paths)}/{len(recs)}  {el/nproc:.1f}s/trk  fails={fails}  eta~{(el/nproc)*(len(todo)-nproc)/3600:.1f}h", flush=True)
        if nproc % CHECKPOINT_EVERY == 0:
            _save(CKPT, X, y, gen, paths, feat_names)

    _save(OUT, X, y, gen, paths, feat_names)
    if os.path.exists(CKPT):
        try: os.remove(CKPT)
        except OSError: pass
    try:
        iq.put(None); p.terminate()
    except Exception:
        pass
    X = np.vstack(X)
    print(f">> POOL DONE  X={X.shape}  human_pool={X.shape[0]}  fails={fails}", flush=True)


if __name__ == "__main__":
    main()
