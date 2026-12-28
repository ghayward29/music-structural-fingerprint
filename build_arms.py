#!/usr/bin/env python3
# Build the random-294 and pool-2000 npz variants: shared AI rows from the full
# run + unmatched FMA pool humans in place of the matched humans. Human gen label
# is set to "human" so echoes_lopo.py treats them as the negative class.
import numpy as np

FULL = "/Users/griffinhayward/echoes_data/echoes_perstem_full.npz"
POOL = "/Users/griffinhayward/echoes_data/echoes_pool_humans.npz"
OUT_RAND = "/Users/griffinhayward/echoes_data/arm_random294.npz"
OUT_POOL = "/Users/griffinhayward/echoes_data/arm_pool2000.npz"
SEED = 42

f = np.load(FULL, allow_pickle=True)
p = np.load(POOL, allow_pickle=True)

fX, fy, fgen, ffeat = f["X"], f["y"].astype(int), f["gen"].astype(str), f["feat_names"].astype(str)
pX, pfeat = p["X"], p["feat_names"].astype(str)

# align pool feature columns to the full-run feature order by name
if list(pfeat) != list(ffeat):
    idx = [list(pfeat).index(n) for n in ffeat]
    pX = pX[:, idx]
    print("aligned pool feature columns to full order")

ai = fy == 1
aiX, aigen = fX[ai], fgen[ai]
nAI = ai.sum()
print(f"AI rows={nAI} across {len(set(aigen))} providers | pool humans={pX.shape[0]}")

rng = np.random.default_rng(SEED)

def write(path, humX):
    X = np.vstack([aiX, humX]).astype(np.float32)
    y = np.concatenate([np.ones(nAI, np.int8), np.zeros(len(humX), np.int8)])
    gen = np.concatenate([aigen, np.array(["human"] * len(humX))])
    np.savez_compressed(path, X=X, y=y, gen=gen, feat_names=ffeat,
                        paths=np.array([""] * len(y)))
    print(f"wrote {path}  X={X.shape}  AI={nAI}  human={len(humX)}")

# random-294: same size as matched, unmatched
perm = rng.permutation(pX.shape[0])
write(OUT_RAND, pX[perm[:294]])
# pool-2000: all unmatched pool humans
write(OUT_POOL, pX)
