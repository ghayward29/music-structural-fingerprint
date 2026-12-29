"""
eval_cnn.py — measure the piano-roll CNN's accuracy on the existing rolls.

The CNN's test accuracy was never recorded at training time. This script loads
the trained weights (classifier/model.pth) and the piano-roll PNGs
(data/rolls/human = label 0, data/rolls/ai = label 1), reproduces the same
seed-42 80/20 split train_classifier.py used, and reports honest metrics.

Only needs: torch, torchvision, Pillow  (all preinstalled on Google Colab).
No music21 / Basic Pitch / Demucs needed — the rolls are already rendered.

Run:
    python eval_cnn.py
    python eval_cnn.py --rolls data/rolls --model classifier/model.pth
"""
import argparse
import glob
import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

SEED = 42

ROLL_TRANSFORM = transforms.Compose([
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class PianoRollCNN(nn.Module):
    """Must match train_classifier.py exactly so the weights load."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(32 * 4 * 4, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.fc(x))


class PianoRollDataset(Dataset):
    def __init__(self, human_dir, ai_dir):
        self.samples = []
        for p in sorted(glob.glob(os.path.join(human_dir, "*.png"))):
            self.samples.append((p, 0))
        for p in sorted(glob.glob(os.path.join(ai_dir, "*.png"))):
            self.samples.append((p, 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return ROLL_TRANSFORM(Image.open(path)), torch.tensor(label, dtype=torch.float32)


def metrics(model, loader):
    tp = tn = fp = fn = 0
    model.eval()
    with torch.no_grad():
        for imgs, labels in loader:
            preds = (model(imgs).squeeze(1) > 0.5).int()
            labels = labels.int()
            for p, y in zip(preds.tolist(), labels.tolist()):
                if p == 1 and y == 1: tp += 1
                elif p == 0 and y == 0: tn += 1
                elif p == 1 and y == 0: fp += 1
                else: fn += 1
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1, (tn, fp, fn, tp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rolls", default="data/rolls")
    ap.add_argument("--model", default="classifier/model.pth")
    args = ap.parse_args()

    ds = PianoRollDataset(os.path.join(args.rolls, "human"), os.path.join(args.rolls, "ai"))
    n_h = sum(1 for _, l in ds.samples if l == 0)
    n_a = sum(1 for _, l in ds.samples if l == 1)
    print(f"Dataset: {len(ds)} rolls  ({n_h} human, {n_a} AI)")

    model = PianoRollCNN()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))

    # Reproduce the training split (seed 42, 80/20).
    torch.manual_seed(SEED)
    n_train = max(1, int(0.8 * len(ds)))
    n_val = len(ds) - n_train
    _, val_set = random_split(ds, [n_train, n_val])

    val_acc, vp, vr, vf1, vcm = metrics(model, DataLoader(val_set, batch_size=16))
    full_acc, fp_, fr, ff1, fcm = metrics(model, DataLoader(ds, batch_size=16))

    print(f"\nHeld-out val split (n={n_val}, seed-42):")
    print(f"  accuracy={val_acc:.3f}  precision={vp:.3f}  recall={vr:.3f}  f1={vf1:.3f}")
    print(f"  confusion (TN,FP,FN,TP)={vcm}")
    print(f"\nWhole set (n={len(ds)}, includes training rolls — upper bound, not a test score):")
    print(f"  accuracy={full_acc:.3f}  f1={ff1:.3f}  confusion (TN,FP,FN,TP)={fcm}")
    print("\nNote: the seed-42 split may not byte-match the original run across torch")
    print("versions, so treat the val number as a close estimate, not an exact replay.")


if __name__ == "__main__":
    main()
