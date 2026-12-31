---
title: StructuralPrint
emoji: 🎼
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Detect AI-generated music by its compositional structure
---

# StructuralPrint

Detect AI-generated music by reading a song's **compositional structure** — how
its instruments are arranged over time — rather than audio fingerprints or
watermarks. It separates a track into six stems (Demucs), measures 52 structural
features, and scores them with a calibrated classifier, with a self-explaining
breakdown of *why*.

Because the signal lives in composition, it generalizes to generators it was
never trained on and survives edits (re-encoding, pitch/time-shift) that wash
watermarks off.

- **Free**, one track at a time. A 30-second window is analyzed, then the upload
  is deleted — nothing is stored.
- First build installs Torch + Demucs and bakes the separation weights into the
  image (~10–15 min). Analysis runs on CPU: roughly 15–40 s per song.

A likelihood, not a verdict — best read alongside other evidence.
Built by Griffin Hayward.
