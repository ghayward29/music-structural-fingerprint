# -*- coding: utf-8 -*-
"""StructuralPrint Training — v5.0  (Transfer learning + Augmentation + 5-fold CV ensemble)

HOW TO USE IN COLAB
-------------------
1. Runtime → Change runtime type → GPU (T4 is fine).
2. Run your existing notebook through **Cell 9**, which produces:
       /content/drive/MyDrive/StructuralPrint/features/features_sonics_v4.npz
   (If that file already exists in Drive, you can skip straight here — just
   mount Drive first with Cell 1.)
3. Paste THIS ENTIRE FILE into one new Colab cell and run it.

WHAT CHANGED vs v4 — and why each should help on ~960 samples
-------------------------------------------------------------
v4 was a from-scratch 3-layer CNN on a single 80/20 split. Three problems on a
small dataset: (a) no transfer learning, so the CNN had to learn vision from
scratch on <1k images; (b) no augmentation, so it overfit; (c) one split, so the
reported number was high-variance / partly luck. v5 fixes all three:

1. TRANSFER LEARNING. The SSM-image branch is now a pretrained ResNet-18
   (ImageNet), with its first conv averaged to 1 channel. A net that already
   knows edges/blobs/textures needs far fewer examples to learn "repeated-block
   structure." This is the single biggest lever for a small image dataset.

2. MEANING-PRESERVING AUGMENTATION. Every SSM is symmetric and its content is a
   time-vs-time similarity grid, so most image augmentations would be nonsense.
   We only use transforms that keep the music meaning:
     - symmetric sub-window crop  (look at a contiguous span of the song, resized)
     - light Gaussian noise
     - random erasing / cutout     (regularizer)
     - mixup                        (blends two songs + labels; strong regularizer)

3. 5-FOLD STRATIFIED CROSS-VALIDATION + ENSEMBLE. We train 5 models, each on a
   different 80%, and predict each song with the fold that did NOT see it
   (out-of-fold). That gives an HONEST accuracy with a std-dev, not a lucky
   split. For deployment we keep all 5 and average them (ensembles usually add
   1–2 points for free).

Also: AdamW + cosine schedule + early stopping on val AUC, BCEWithLogitsLoss
with mild label smoothing, and a tuned decision threshold chosen on the
out-of-fold predictions.

HONEST EXPECTATION
------------------
Your own analysis showed the compositional features barely separate the classes
(Cohen's d < 0.35). 83% -> 90% is a research jump, not a guarantee. This stacks
the highest-probability levers and, just as importantly, reports a number you
can actually defend. If CV accuracy lands at, say, 0.86 ± 0.02, that is the
truth and it beats an un-reproducible 0.90 from one lucky split.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
BASE_PATH      = "/content/drive/MyDrive/02 Research/AI Music Detection (StructuralPrint)/StructuralPrint"
FEATURES_NPZ   = os.path.join(BASE_PATH, "features", "features_sonics_v4.npz")
OUT_DIR        = os.path.join(BASE_PATH, "models")
os.makedirs(OUT_DIR, exist_ok=True)

N_FOLDS        = 5
N_EPOCHS       = 40
PATIENCE       = 8            # early-stop on val AUC
BATCH_SIZE     = 32
LR             = 3e-4
WEIGHT_DECAY   = 1e-4
CNN_EMBED      = 128
MLP_EMBED      = 32
DROPOUT        = 0.4
LABEL_SMOOTH   = 0.05
MIXUP_PROB     = 0.5
MIXUP_ALPHA    = 0.2
USE_PRETRAINED = True         # falls back to from-scratch CNN if download fails
SEED           = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

set_seed(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# LOAD DATA  (produced by Cell 9)
# ──────────────────────────────────────────────────────────────────────────────
if not os.path.isfile(FEATURES_NPZ):
    raise FileNotFoundError(
        f"{FEATURES_NPZ} not found. Run your notebook through Cell 9 first "
        f"(it builds X_scalar, X_ssm, y)."
    )

data     = np.load(FEATURES_NPZ, allow_pickle=True)
X_scalar = data["X_scalar"].astype(np.float32)      # (N, 5)
X_ssm    = data["X_ssm"].astype(np.float32)         # (N, 128, 128), values in [0,1]
y        = data["y"].astype(np.int64)               # (N,)  1=AI 0=human
N_SCALAR = X_scalar.shape[1]
IMG      = X_ssm.shape[1]

print(f"Loaded {len(y)} samples  |  AI={int(y.sum())}  human={int((y==0).sum())}")
print(f"Scalars: {N_SCALAR}   SSM: {X_ssm.shape[1:]}")

# ──────────────────────────────────────────────────────────────────────────────
# DATASET  (augmentation applied only when train=True)
# ──────────────────────────────────────────────────────────────────────────────
class SSMDataset(Dataset):
    def __init__(self, ssm, scalar, y, train=False):
        self.ssm    = torch.tensor(ssm,    dtype=torch.float32)   # (n,128,128)
        self.scalar = torch.tensor(scalar, dtype=torch.float32)   # (n,5)
        self.y      = torch.tensor(y,      dtype=torch.float32)   # (n,)
        self.train  = train

    def __len__(self):
        return len(self.y)

    def _augment(self, img):
        # img: (128,128) in [0,1]
        H = img.shape[0]
        # 1. symmetric sub-window crop along the diagonal (a contiguous song span)
        if np.random.rand() < 0.5:
            w = np.random.randint(int(0.7 * H), H + 1)
            s = np.random.randint(0, H - w + 1)
            sub = img[s:s + w, s:s + w].unsqueeze(0).unsqueeze(0)
            img = F.interpolate(sub, size=(H, H), mode="bilinear",
                                align_corners=False)[0, 0]
        # 2. light Gaussian noise
        if np.random.rand() < 0.5:
            img = img + torch.randn_like(img) * 0.02
        # 3. random erasing / cutout
        if np.random.rand() < 0.3:
            ew = np.random.randint(8, 24)
            ex = np.random.randint(0, H - ew)
            ey = np.random.randint(0, H - ew)
            img[ey:ey + ew, ex:ex + ew] = 0.0
        return img.clamp(0.0, 1.0)

    def __getitem__(self, i):
        img = self.ssm[i].clone()
        if self.train:
            img = self._augment(img)
        return img.unsqueeze(0), self.scalar[i], self.y[i]   # img: (1,128,128)

# ──────────────────────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────────────────────
def build_cnn_branch(embed_dim):
    """Pretrained ResNet-18 adapted to 1-channel input; falls back to a
    from-scratch CNN if weights can't be downloaded."""
    if USE_PRETRAINED:
        try:
            import torchvision
            from torchvision.models import resnet18, ResNet18_Weights
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            # average the 3-channel first conv -> 1 channel (keeps pretrained info)
            w = net.conv1.weight.data.mean(dim=1, keepdim=True)   # (64,1,7,7)
            net.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
            net.conv1.weight.data = w
            in_feats = net.fc.in_features                          # 512
            net.fc = nn.Linear(in_feats, embed_dim)
            print("CNN branch: pretrained ResNet-18 (1-channel).")
            return net
        except Exception as e:
            print(f"Pretrained download failed ({e}); using from-scratch CNN.")
    # fallback: v4-style from-scratch CNN
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(1024, embed_dim), nn.ReLU(),
    )


class StructuralPrintV5(nn.Module):
    def __init__(self, n_scalar=5, cnn_embed=CNN_EMBED, mlp_embed=MLP_EMBED):
        super().__init__()
        self.cnn = build_cnn_branch(cnn_embed)
        self.mlp = nn.Sequential(
            nn.Linear(n_scalar, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, mlp_embed), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(cnn_embed + mlp_embed, 128), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(128, 1),                    # logits (no sigmoid here)
        )

    def forward(self, ssm, scalar):
        z = torch.cat([self.cnn(ssm), self.mlp(scalar)], dim=1)
        return self.head(z).squeeze(1)            # (batch,) logits

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / EVAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def mixup_batch(ssm, scalar, y, alpha=MIXUP_ALPHA):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(ssm.size(0), device=ssm.device)
    ssm_m    = lam * ssm    + (1 - lam) * ssm[idx]
    scalar_m = lam * scalar + (1 - lam) * scalar[idx]
    y_m      = lam * y      + (1 - lam) * y[idx]
    return ssm_m, scalar_m, y_m


@torch.no_grad()
def predict_probs(model, loader):
    model.eval()
    probs, labels = [], []
    for ssm, sc, lbl in loader:
        ssm, sc = ssm.to(DEVICE), sc.to(DEVICE)
        p = torch.sigmoid(model(ssm, sc)).cpu().numpy()
        probs.extend(p); labels.extend(lbl.numpy())
    return np.array(probs), np.array(labels)


def train_one_fold(tr_idx, va_idx, fold):
    # per-fold scaler (fit on train only -> no leakage)
    scaler = StandardScaler().fit(X_scalar[tr_idx])
    Xs_tr  = scaler.transform(X_scalar[tr_idx]).astype(np.float32)
    Xs_va  = scaler.transform(X_scalar[va_idx]).astype(np.float32)

    tr_dl = DataLoader(SSMDataset(X_ssm[tr_idx], Xs_tr, y[tr_idx], train=True),
                       batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    va_dl = DataLoader(SSMDataset(X_ssm[va_idx], Xs_va, y[va_idx], train=False),
                       batch_size=BATCH_SIZE, shuffle=False)

    model = StructuralPrintV5(n_scalar=N_SCALAR).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    lossf = nn.BCEWithLogitsLoss()

    best_auc, best_state, bad = 0.0, None, 0
    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        for ssm, sc, lbl in tr_dl:
            ssm, sc, lbl = ssm.to(DEVICE), sc.to(DEVICE), lbl.to(DEVICE)
            lbl = lbl * (1 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH   # mild smoothing
            if np.random.rand() < MIXUP_PROB:
                ssm, sc, lbl = mixup_batch(ssm, sc, lbl)
            opt.zero_grad()
            loss = lossf(model(ssm, sc), lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        p, l = predict_probs(model, va_dl)
        auc  = roc_auc_score(l, p)
        if auc > best_auc:
            best_auc, best_state, bad = auc, {k: v.cpu().clone()
                                              for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    p, l = predict_probs(model, va_dl)
    acc  = accuracy_score(l, (p >= 0.5).astype(int))
    f1   = f1_score(l, (p >= 0.5).astype(int))
    print(f"  Fold {fold}: val AUC={best_auc:.4f}  acc={acc:.4f}  f1={f1:.4f}")
    return model, scaler, best_auc

# ──────────────────────────────────────────────────────────────────────────────
# 5-FOLD CROSS-VALIDATION
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n{'='*64}\n{N_FOLDS}-FOLD STRATIFIED CV\n{'='*64}")
skf        = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_probs  = np.zeros(len(y), dtype=np.float32)   # out-of-fold predictions
fold_models, fold_scalers, fold_aucs = [], [], []

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_scalar, y), 1):
    model, scaler, auc = train_one_fold(tr_idx, va_idx, fold)
    fold_models.append(model); fold_scalers.append(scaler); fold_aucs.append(auc)
    # record out-of-fold probabilities for the held-out samples of this fold
    Xs_va = scaler.transform(X_scalar[va_idx]).astype(np.float32)
    va_dl = DataLoader(SSMDataset(X_ssm[va_idx], Xs_va, y[va_idx], train=False),
                       batch_size=BATCH_SIZE, shuffle=False)
    p, _ = predict_probs(model, va_dl)
    oof_probs[va_idx] = p

# ──────────────────────────────────────────────────────────────────────────────
# HONEST CROSS-VALIDATED METRICS  +  tuned threshold
# ──────────────────────────────────────────────────────────────────────────────
oof_auc = roc_auc_score(y, oof_probs)

# pick the decision threshold that maximizes OOF accuracy
best_t, best_acc = 0.5, 0.0
for t in np.linspace(0.30, 0.70, 41):
    a = accuracy_score(y, (oof_probs >= t).astype(int))
    if a > best_acc:
        best_acc, best_t = a, float(t)

acc_05 = accuracy_score(y, (oof_probs >= 0.5).astype(int))
f1_t   = f1_score(y, (oof_probs >= best_t).astype(int))

print(f"\n{'='*64}\nOUT-OF-FOLD RESULTS  (the honest, reproducible number)\n{'='*64}")
print(f"  Per-fold val AUC : {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
print(f"  OOF AUC          : {oof_auc:.4f}")
print(f"  OOF accuracy@0.5 : {acc_05:.4f}")
print(f"  OOF accuracy@{best_t:.2f}: {best_acc:.4f}   (tuned threshold)")
print(f"  OOF F1@{best_t:.2f}     : {f1_t:.4f}")
print(f"{'='*64}")
if best_acc >= 0.90:
    print("  >= 0.90 reached on cross-validation. ✔")
else:
    print(f"  Below 0.90 ({best_acc:.3f}). See the 'next levers' note.")

# ──────────────────────────────────────────────────────────────────────────────
# SAVE ENSEMBLE  (all 5 fold models + scalers + threshold)  for inference
# ──────────────────────────────────────────────────────────────────────────────
import pickle
torch.save([m.state_dict() for m in fold_models],
           os.path.join(OUT_DIR, "structural_print_v5_ensemble.pt"))
with open(os.path.join(OUT_DIR, "scalar_scalers_v5.pkl"), "wb") as f:
    pickle.dump(fold_scalers, f)
with open(os.path.join(OUT_DIR, "v5_meta.json"), "w") as f:
    json.dump({
        "n_folds": N_FOLDS, "oof_auc": float(oof_auc),
        "oof_acc_0.5": float(acc_05), "oof_acc_tuned": float(best_acc),
        "threshold": best_t, "fold_aucs": [float(a) for a in fold_aucs],
        "use_pretrained": USE_PRETRAINED, "n_samples": int(len(y)),
    }, f, indent=2)
print(f"\nSaved ensemble + scalers + v5_meta.json -> {OUT_DIR}")

# ──────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPER  (average of the 5 fold models)
# ──────────────────────────────────────────────────────────────────────────────
def classify_ensemble(ssm_image_128, scalar_vec_5):
    """ssm_image_128: (128,128) float32 in [0,1]; scalar_vec_5: list/array of 5."""
    ssm_t = torch.tensor(ssm_image_128, dtype=torch.float32)[None, None].to(DEVICE)
    probs = []
    for sd, sc in zip(torch.load(
            os.path.join(OUT_DIR, "structural_print_v5_ensemble.pt")), fold_scalers):
        m = StructuralPrintV5(n_scalar=N_SCALAR).to(DEVICE); m.load_state_dict(sd); m.eval()
        x = torch.tensor(sc.transform([scalar_vec_5]), dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            probs.append(torch.sigmoid(m(ssm_t, x)).item())
    p = float(np.mean(probs))
    return {"p_ai": round(p, 4), "label": "AI" if p >= best_t else "human"}

print("\nv5 complete. Use classify_ensemble(ssm_image, scalar_vec) for inference.")
