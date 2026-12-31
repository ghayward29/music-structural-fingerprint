# Deploying StructuralPrint to a Hugging Face Space

The bundle in `build/` is a complete, self-contained HF **Docker Space**. The
steps that need your account / credentials are marked **[you]** — I won't create
the account, accept terms, or handle your token.

## 1. Build the bundle (me or you)

```bash
bash deploy/space/build.sh
```

Produces `deploy/space/build/` with: `Dockerfile`, `README.md`,
`requirements.txt`, `.dockerignore`, `src/stem_features_v2.py`, and
`webapp/{server.py, model/, static/}`.

## 2. Create the Space — [you]

On <https://huggingface.co/new-space>:
- **Owner:** your account · **Space name:** `structuralprint`
- **SDK:** Docker → **Blank**
- **Hardware:** CPU basic (free) · **Visibility:** Public
- Create it (this is where HF's terms are accepted).

## 3. Push the bundle

Get a write token at <https://huggingface.co/settings/tokens> (role: *write*).
Then:

```bash
git clone https://huggingface.co/spaces/<YOUR-HF-USERNAME>/structuralprint hf-space
cp -R deploy/space/build/. hf-space/
cd hf-space
git add -A
git commit -m "Deploy StructuralPrint detector"
git push
```

On `git push`, the username is your HF handle and the **password is the write
token** (not your account password). Or run `huggingface-cli login` once first
to cache it. **[you]** enter the token — I don't handle it.

## 4. Watch the build

The Space's **Logs** tab shows the Docker build: it installs Torch + Demucs and
bakes the separation weights into the image — **~10–15 min** the first time.
When it finishes, the detector is live at
`https://huggingface.co/spaces/<YOUR-HF-USERNAME>/structuralprint`.

## Notes / likely first fixes
- **If the build fails on a torch/torchaudio/demucs version conflict:** that's
  the pin to adjust in `Dockerfile` + `requirements.txt` (the one combination I
  couldn't build-test locally). Send me the log line and I'll fix it.
- **Cold starts:** a free Space sleeps after inactivity; the next visit waits for
  the container to wake (model load at startup).
- **Contact link:** `webapp/static/index.html` has a placeholder
  `CONTACT@EXAMPLE.COM` in the "For platforms" section — set your real address
  before you share it widely.
- **Retraining later:** if you retrain with `webapp/train_model.py`, use the same
  scikit-learn the Space pins (1.6.1) so the model bundle matches cleanly.
