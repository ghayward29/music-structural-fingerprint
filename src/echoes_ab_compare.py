# echoes_ab_compare.py
# ---------------------------------------------------------------------------
# Side-by-side Demucs vs DeFormer readout for the stem-separator A/B
# (see docs/DEFORMER_AB_PLAN.md). Runs the SAME leave-one-provider-out (LOPO)
# harness from echoes_lopo.py on two feature files -- one per separator -- and
# prints a markdown table of mean LOPO AUC, the generalization gap, and the
# across-provider spread, so you can read whether the separator moved the
# cross-generator number.
#
# It reuses echoes_lopo.py's exact functions (execs its head -- the data load +
# lopo()/in_domain() defs -- dropping its own print loop), once per file, with
# the identical config injected into both, so the only difference is the npz.
#
# NOTE: this compares aggregate LOPO AUC under one config + SEED; it is NOT a
# per-track paired test (the two runs may drop different failed-extraction
# tracks, so human-split indices need not line up track-for-track).
#
# Colab usage:
#   BASE  = "/content/drive/MyDrive/.../StructuralPrint"
#   NPZ_A = BASE + "/features/echoes_perstem.npz"            # demucs
#   NPZ_B = BASE + "/features/echoes_perstem_deformer.npz"   # deformer
#   exec(open(BASE + "/code/echoes_ab_compare.py").read())
# ---------------------------------------------------------------------------

import os
import numpy as np

# ---- config (override via globals before exec) ---------------------------
BASE      = globals().get("BASE", ".")
CODE_DIR  = globals().get("CODE_DIR", BASE + "/code")
LOPO_SRC  = globals().get("LOPO_SRC", CODE_DIR + "/echoes_lopo.py")
NPZ_A     = globals().get("NPZ_A", BASE + "/features/echoes_perstem.npz")
NPZ_B     = globals().get("NPZ_B", BASE + "/features/echoes_perstem_deformer.npz")
LABEL_A   = globals().get("LABEL_A", "demucs")
LABEL_B   = globals().get("LABEL_B", "deformer")
OUT_MD    = globals().get("OUT_MD", None)        # path to also write the table; None = print only
# Restrict BOTH files to the tracks present in both (matched by audio basename)
# before running LOPO. Use this when one arm is a subsample of the other, so the
# comparison is on the IDENTICAL track set rather than full-vs-subset.
ALIGN_BASENAMES = globals().get("ALIGN_BASENAMES", False)

# harness config shared by BOTH runs (keep identical -> only the separator varies)
ARMS           = globals().get("ARMS", ["all", "consistency", "lowvar"])
MODELS         = globals().get("MODELS", ["logreg", "hgb"])
SEED           = globals().get("SEED", 0)
N_HUMAN_SPLITS = globals().get("N_HUMAN_SPLITS", 5)
HUMAN_TEST_FRAC = globals().get("HUMAN_TEST_FRAC", 0.5)

_HARNESS_KEYS = ("ARMS", "MODELS", "SEED", "N_HUMAN_SPLITS", "HUMAN_TEST_FRAC",
                 "CONSIST_MIN_AGREE", "STRENGTH_MIN", "LOWVAR_KEEP", "CORE_FRAC")


def _harness(npz_path):
    """Exec echoes_lopo.py's head (data load + function defs, no run loop) with
    this comparison's config injected, so lopo()/in_domain() are bound to that
    file's data under the shared harness settings."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(npz_path)
    with open(LOPO_SRC) as f:
        src = f.read()
    assert "# ---- run" in src, "run marker not found in echoes_lopo.py"
    head = src.split("# ---- run")[0]
    ns = {"BASE": BASE, "NPZ": npz_path}
    for k in _HARNESS_KEYS:                       # forward any overridden harness knob
        if k in globals():
            ns[k] = globals()[k]
        elif k in ("ARMS", "MODELS", "SEED", "N_HUMAN_SPLITS", "HUMAN_TEST_FRAC"):
            ns[k] = globals().get(k)              # the always-present ones above
    exec(compile(head, LOPO_SRC, "exec"), ns)
    for fn in ("lopo", "in_domain"):
        assert fn in ns, f"{fn}() not found after exec'ing {LOPO_SRC} head"
    return ns


def _scores(ns):
    """{(model, arm): (mean_lopo_auc, across_provider_std, gap, worst_auc)}."""
    out = {}
    for model in MODELS:
        for arm in ARMS:
            rows, _ = ns["lopo"](arm, model)      # rows: (held, auc, bacc, nfeat, n_ai)
            aucs = np.array([r[1] for r in rows], float)
            idom = ns["in_domain"](arm, model)
            out[(model, arm)] = (float(aucs.mean()), float(aucs.std()),
                                 float(idom - aucs.mean()), float(aucs.min()))
    return out


def _align_common(npz_a, npz_b, out_a, out_b):
    """Filter both npz to tracks whose audio basename is in BOTH files, so a
    subsampled arm is scored against the SAME tracks in the other arm (fair A/B
    on a subset). Echoes/FMA basenames are unique, so basename match is safe."""
    da = np.load(npz_a, allow_pickle=True)
    db = np.load(npz_b, allow_pickle=True)
    ba = [os.path.basename(str(p)) for p in da["paths"]]
    bb = [os.path.basename(str(p)) for p in db["paths"]]
    common = set(ba) & set(bb)

    def _w(d, names, out):
        m = np.array([n in common for n in names], bool)
        np.savez_compressed(out, X=d["X"][m], y=d["y"][m], gen=d["gen"][m],
                            feat_names=d["feat_names"], paths=d["paths"][m])
        return int(m.sum())

    na, nb = _w(da, ba, out_a), _w(db, bb, out_b)
    print(f">> aligned on {len(common)} common tracks by basename "
          f"(A kept {na}, B kept {nb})")
    return out_a, out_b


def compare():
    print(f">> A = {LABEL_A}: {NPZ_A}")
    print(f">> B = {LABEL_B}: {NPZ_B}")
    na, nb = NPZ_A, NPZ_B
    if ALIGN_BASENAMES:
        na, nb = _align_common(NPZ_A, NPZ_B,
                               BASE + "/features/_ab_align_A.npz",
                               BASE + "/features/_ab_align_B.npz")
    A = _scores(_harness(na))
    B = _scores(_harness(nb))

    lines = [
        f"### Separator A/B: {LABEL_A} vs {LABEL_B} (mean LOPO AUC)",
        "",
        f"| model | arm | {LABEL_A} AUC | {LABEL_B} AUC | Δ (B−A) | {LABEL_A} gap | {LABEL_B} gap |",
        "|---|---|---|---|---|---|---|",
    ]
    deltas = []
    for model in MODELS:
        for arm in ARMS:
            a_auc, a_sd, a_gap, _ = A[(model, arm)]
            b_auc, b_sd, b_gap, _ = B[(model, arm)]
            d = b_auc - a_auc
            deltas.append(d)
            flag = "  **+**" if d >= 0.02 else ("  _−_" if d <= -0.02 else "")
            lines.append(
                f"| {model} | {arm} | {a_auc:.3f} ±{a_sd:.3f} | "
                f"{b_auc:.3f} ±{b_sd:.3f} | {d:+.3f}{flag} | {a_gap:+.3f} | {b_gap:+.3f} |")
    lines += [
        "",
        f"±x = std of per-held-provider AUC (across-provider spread). "
        f"Δ = {LABEL_B} − {LABEL_A}; **+** / _−_ mark |Δ| ≥ 0.02. "
        f"Decision bar: adopt the finding only if Δ ≥ +0.02–0.03 beyond the "
        f"spread without widening the gap (see docs/DEFORMER_AB_PLAN.md §4).",
        f"Mean Δ across {len(deltas)} model×arm cells: {np.mean(deltas):+.3f}.",
    ]
    md = "\n".join(lines)
    print("\n" + md + "\n")
    if OUT_MD:
        os.makedirs(os.path.dirname(OUT_MD) or ".", exist_ok=True)
        with open(OUT_MD, "w") as f:
            f.write(md + "\n")
        print(">> wrote", OUT_MD)
    return md


_MD = compare()
