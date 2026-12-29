#!/usr/bin/env python3
"""Train and persist the StructuralPrint production model for the web app.

Trains on the balanced full-corpus features (arm_pool2000.npz: 4,468 AI across
12 generators + 1,999 unmatched FMA humans). Saves a calibrated gradient-boosting
classifier for the verdict, a logistic-regression companion for signed per-feature
contributions (the explainer), the scaler, and class statistics used to tell the
user how their song compares to typical human / AI values.
"""
import json
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

NPZ = "/Users/griffinhayward/echoes_data/arm_pool2000.npz"
OUT = "/Users/griffinhayward/Library/Mobile Documents/com~apple~CloudDocs/Knowledge/Work/Claude Projects/Structural Print/webapp/model/structuralprint.joblib"
SEED = 0

d = np.load(NPZ, allow_pickle=True)
X = np.nan_to_num(d["X"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
y = d["y"].astype(int)
feat = d["feat_names"].astype(str).tolist()
print(f"X={X.shape}  AI={int((y==1).sum())}  human={int((y==0).sum())}  feats={len(feat)}")

scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

# --- verdict model: calibrated HGB -----------------------------------------
base = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06,
                                      max_iter=400, l2_regularization=1.0,
                                      random_state=SEED)
clf = CalibratedClassifierCV(base, method="isotonic", cv=5)
clf.fit(Xs, y)

# honest held-out quality estimate (5-fold CV on the same data)
cvp = cross_val_predict(
    HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=400,
                                   l2_regularization=1.0, random_state=SEED),
    Xs, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    method="predict_proba")[:, 1]
auc = float(roc_auc_score(y, cvp))
bacc = float(balanced_accuracy_score(y, (cvp >= 0.5).astype(int)))
print(f"in-domain 5-fold AUC={auc:.3f}  bAcc={bacc:.3f}")

# --- explainer companion: logistic regression (signed coefficients) --------
logreg = LogisticRegression(max_iter=4000, class_weight="balanced", C=1.0).fit(Xs, y)
coef = logreg.coef_[0]  # per standardized feature; >0 pushes toward AI

# --- class statistics for human-readable comparison -----------------------
ai, hu = y == 1, y == 0
stats = {
    "mean": X.mean(0).tolist(),
    "std": (X.std(0) + 1e-9).tolist(),
    "ai_mean": X[ai].mean(0).tolist(),
    "human_mean": X[hu].mean(0).tolist(),
    # univariate separability + direction (does a HIGH value mean AI?)
    "uni_auc": [float(roc_auc_score(y, X[:, j])) for j in range(X.shape[1])],
}

bundle = {
    "scaler": scaler,
    "clf": clf,
    "logreg_coef": coef.tolist(),
    "feat_names": feat,
    "stats": stats,
    "meta": {
        "n_ai": int(ai.sum()), "n_human": int(hu.sum()),
        "n_generators": 12, "clip_secs": 30,
        "cv_auc": auc, "cv_bacc": bacc,
        "lopo_auc": 0.841,  # from the full-corpus pool-2000 LOPO arm
        "trained_on": "Echoes (12 generators) vs FMA, balanced",
    },
}
joblib.dump(bundle, OUT)
print("saved ->", OUT)
print(json.dumps(bundle["meta"], indent=2))
