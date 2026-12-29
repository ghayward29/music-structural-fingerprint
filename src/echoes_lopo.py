# echoes_lopo.py
# ---------------------------------------------------------------------------
# Leave-One-Provider-Out (LOPO) cross-generator evaluation of StructuralPrint
# per-stem features, on the Echoes corpus produced by echoes_extract.py.
#
# For each AI provider in turn: train on ALL other providers' AI tracks plus a
# disjoint random split of the human tracks, then test on the held-out
# provider's AI plus the held-out humans. Averaged over several human splits.
# This is the leak-free version of your feature_transfer finding: the
# "invariant core" feature selection only ever sees the TRAINING providers.
#
# Three feature-selection arms are compared:
#   "all"          - all features (baseline)
#   "consistency"  - keep features whose AI-vs-human direction AGREES across the
#                    training providers (your generalizable compositional core)
#   "lowvar"       - keep features with the smallest across-provider variance in
#                    their signed effect (low generator-dependence)
# ...x two models: LogReg (robust) and HGB (expected to overfit generator tells).
# An in-domain pooled 5-fold AUC is printed as the ceiling, so you can read the
# generalization gap directly.
#
# Colab usage:
#   BASE = "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)/StructuralPrint"
#   NPZ  = BASE + "/features/echoes_perstem.npz"
#   exec(open(BASE + "/code/echoes_lopo.py").read())
# ---------------------------------------------------------------------------

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score

# ---- config --------------------------------------------------------------
BASE              = globals().get("BASE", ".")
NPZ               = globals().get("NPZ", BASE + "/features/echoes_perstem.npz")
ARMS              = globals().get("ARMS", ["all", "consistency", "lowvar"])
MODELS            = globals().get("MODELS", ["logreg", "hgb"])
N_HUMAN_SPLITS    = globals().get("N_HUMAN_SPLITS", 5)     # human train/test resamples averaged per fold
HUMAN_TEST_FRAC   = globals().get("HUMAN_TEST_FRAC", 0.5)
CONSIST_MIN_AGREE = globals().get("CONSIST_MIN_AGREE", 1.0)  # fraction of train providers that must agree on sign
STRENGTH_MIN      = globals().get("STRENGTH_MIN", 0.05)      # min median |AUC-0.5| across train providers
LOWVAR_KEEP       = globals().get("LOWVAR_KEEP", 20)         # #features kept by the lowvar arm
CORE_FRAC         = globals().get("CORE_FRAC", 0.8)          # a feature is "stable core" if kept in >= this frac of folds
SEED              = globals().get("SEED", 0)
rng = np.random.default_rng(SEED)

d = np.load(NPZ, allow_pickle=True)
X   = d["X"].astype(np.float64)
y   = d["y"].astype(int)
gen = d["gen"].astype(str)
feat = d["feat_names"].astype(str)
# guard against NaN/inf from any flaky extraction
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

providers   = sorted(set(gen[y == 1]))
hum_idx_all = np.where(y == 0)[0]
print(f"loaded X={X.shape} | {len(providers)} AI providers | {len(hum_idx_all)} human")
print("providers:", providers)
assert len(providers) >= 3, "LOPO needs >= 3 AI providers to be meaningful."

def _mk_model(kind):
    if kind == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06,
                                          max_iter=400, l2_regularization=1.0,
                                          random_state=SEED)

def _signed_auc(col, yb):
    # univariate separability; >0.5 means higher value predicts AI
    try:
        return roc_auc_score(yb, col)
    except Exception:
        return 0.5

def _select(tr, arm):
    """Return feature-column indices chosen using TRAIN rows only (leak-free)."""
    if arm == "all":
        return np.arange(X.shape[1])
    ytr, gtr = y[tr], gen[tr]
    tr_provs = sorted(set(gtr[ytr == 1]))
    h_rows = tr[ytr == 0]
    dirs, strengths = [], []
    for p in tr_provs:
        a_rows = tr[(ytr == 1) & (gtr == p)]
        sub = np.concatenate([a_rows, h_rows])
        yb = np.concatenate([np.ones(len(a_rows)), np.zeros(len(h_rows))])
        aucs = np.array([_signed_auc(X[sub, j], yb) for j in range(X.shape[1])])
        dirs.append(np.sign(aucs - 0.5))
        strengths.append(np.abs(aucs - 0.5))
    dirs = np.asarray(dirs)            # [P, F]  per-provider sign
    strengths = np.asarray(strengths)  # [P, F]  per-provider strength
    if arm == "consistency":
        maj = np.sign(dirs.sum(0))
        agree = (dirs == maj).mean(0)
        med = np.median(strengths, 0)
        keep = np.where((agree >= CONSIST_MIN_AGREE) & (med >= STRENGTH_MIN) & (maj != 0))[0]
        if len(keep) < 3:                       # fallback: strongest-median features
            keep = np.argsort(-med)[:max(3, LOWVAR_KEEP)]
        return keep
    if arm == "lowvar":
        signed = strengths * dirs
        var = signed.var(0)
        mag = np.abs(signed.mean(0))
        score = mag / (var + 1e-6)
        return np.argsort(-score)[:LOWVAR_KEEP]
    raise ValueError(f"unknown arm {arm!r}")

def _fit_eval(tr, te, arm, model):
    cols = _select(tr, arm)
    sc = StandardScaler().fit(X[np.ix_(tr, cols)])
    Xtr = sc.transform(X[np.ix_(tr, cols)])
    Xte = sc.transform(X[np.ix_(te, cols)])
    m = _mk_model(model).fit(Xtr, y[tr])
    p = m.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    return (roc_auc_score(y[te], p),
            accuracy_score(y[te], pred),
            balanced_accuracy_score(y[te], pred),
            cols)

def lopo(arm, model):
    out = []
    sel_count = np.zeros(X.shape[1])   # how often each feature is selected across folds
    n_folds = 0
    for held in providers:
        ai_te = np.where((y == 1) & (gen == held))[0]
        ai_tr = np.where((y == 1) & (gen != held))[0]
        aucs, baccs, ncols = [], [], []
        for _ in range(N_HUMAN_SPLITS):
            hp = rng.permutation(hum_idx_all)
            ncut = max(1, int(round(len(hp) * HUMAN_TEST_FRAC)))
            h_te, h_tr = hp[:ncut], hp[ncut:]
            tr = np.concatenate([ai_tr, h_tr])
            te = np.concatenate([ai_te, h_te])
            auc, _, bacc, cols = _fit_eval(tr, te, arm, model)
            aucs.append(auc); baccs.append(bacc); ncols.append(len(cols))
            sel_count[np.asarray(cols)] += 1
            n_folds += 1
        out.append((held, float(np.mean(aucs)), float(np.mean(baccs)),
                    int(np.mean(ncols)), len(ai_te)))
    return out, (sel_count, n_folds)

def in_domain(arm, model):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = [_fit_eval(tr, te, arm, model)[0] for tr, te in skf.split(X, y)]
    return float(np.mean(aucs))

# ---- run ------------------------------------------------------------------
for model in MODELS:
    for arm in ARMS:
        rows, (sel_count, n_folds) = lopo(arm, model)
        mean_auc = np.mean([r[1] for r in rows])
        mean_bacc = np.mean([r[2] for r in rows])
        nfeat = rows[0][3]
        idom = in_domain(arm, model)
        print(f"\n=== model={model}  arm={arm}  (~{nfeat} feats/fold) ===")
        print(f"  in-domain pooled 5-fold AUC : {idom:.3f}")
        for held, a, b, nc, n in sorted(rows, key=lambda r: r[1]):
            print(f"    held-out {held:<16} AUC {a:.3f}  bAcc {b:.3f}  (n_ai={n})")
        print(f"  >> MEAN LOPO AUC {mean_auc:.3f}  bAcc {mean_bacc:.3f}"
              f"   | generalization gap {idom - mean_auc:+.3f}")
        if arm != "all" and n_folds:
            freq = sel_count / n_folds
            order = np.argsort(-freq)
            top = [(str(feat[j]), round(float(freq[j]), 2)) for j in order[:12] if freq[j] > 0]
            core = [str(feat[j]) for j in order if freq[j] >= CORE_FRAC]
            print(f"  selection frequency (top): {top}")
            print(f"  stable core (kept in >={int(CORE_FRAC*100)}% of folds; {len(core)}): {core}")
