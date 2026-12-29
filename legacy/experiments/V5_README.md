# StructuralPrint v5 — how to run & what to expect

**File:** `experiments/structuralprint_training_v5.py`
**Goal:** push the CNN+MLP above the v4 baseline toward 90%, with an *honest,
reproducible* number.

## Run it (Colab)
1. Open your StructuralPrint notebook in Colab. **Runtime → Change runtime type → GPU.**
2. Run **Cell 1** (mount Drive). If `features/features_sonics_v4.npz` already
   exists in your Drive, you can skip Cells 2–9. If not, run through **Cell 9**
   to (re)build it.
3. Make a new cell, paste the entire contents of
   `structuralprint_training_v5.py`, and run. ~10–25 min on a T4.
4. Read the **OUT-OF-FOLD RESULTS** block it prints — that's your real number.

## What it changes vs v4 (the interview-ready version)
- **Transfer learning:** the SSM branch is now a pretrained ResNet-18 adapted to
  1 channel, instead of a from-scratch 3-layer CNN. Biggest lever on <1k images.
- **Augmentation:** symmetric sub-window crops, light noise, cutout, and mixup —
  only transforms that preserve the music meaning of a symmetric similarity grid.
- **5-fold cross-validation + ensemble:** trains 5 models, scores each song with
  the fold that didn't see it (out-of-fold), and reports accuracy ± std. For
  inference it averages all 5. No more single-lucky-split numbers.
- **Training hygiene:** AdamW, cosine schedule, early stopping on val AUC,
  BCEWithLogits + mild label smoothing, and a decision threshold tuned on OOF.

## Outputs (saved to Drive `models/`)
- `structural_print_v5_ensemble.pt` — the 5 fold models
- `scalar_scalers_v5.pkl` — the 5 per-fold scalers
- `v5_meta.json` — AUC, accuracy@0.5, tuned accuracy, threshold, per-fold AUCs

## If it lands below 90% (likely on the first run — that's fine)
Your own finding is that these features barely separate the classes, so expect
incremental gains. In order of payoff, the next levers:
1. **More data.** You have ~960. Doubling the human side (more YouTube pulls) or
   adding more Suno/Udio tracks is the single biggest lever. Nothing beats data.
2. **Higher-resolution SSM.** v4 uses `HOP_LENGTH=2048`; dropping to 512 (4× finer
   time grid, slower extraction) sharpens the repetition structure the CNN reads.
3. **Add note-level features to the MLP branch.** Right now the MLP sees only 5
   audio scalars. Feeding in the 28 note-level features (your `mel_`/`all_`
   interval + rhythm features) gives the model a second, independent view.
4. **Try a stronger backbone** (resnet34 / efficientnet_b0) — flip `USE_PRETRAINED`
   logic in `build_cnn_branch`. Watch for overfitting; rely on the CV number.
5. **Calibrate + ensemble with the gradient-boosted model.** Average the v5
   ensemble's probability with the merged-38 HGB model's probability. Two very
   different model families often combine well.

## One honesty note for the interview
Report the **out-of-fold CV accuracy**, not a single-split best. If someone asks
"how do you know it's not overfit?", the answer is: "It's 5-fold cross-validated,
every song scored by a model that never saw it, and I report the mean and std."
That sentence is worth more than two points of cherry-picked accuracy.
