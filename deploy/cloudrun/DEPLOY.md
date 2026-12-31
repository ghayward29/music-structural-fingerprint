# Deploy StructuralPrint to Google Cloud Run (free tier)

The detector runs as the exact Docker container in this folder. Cloud Run builds it
remotely (no Docker needed on your Mac), serves it publicly, and **scales to zero** —
so you pay nothing when no one is using it.

## What it costs
- **Compute: $0** for demo traffic. Cloud Run's free tier covers ~180k vCPU-seconds and
  2M requests/month; at ~20–40 vCPU-seconds per analysis that's thousands of songs free,
  and $0 while idle.
- **Image storage: a few cents/month at most.** The built image is ~2–3 GB; Artifact
  Registry gives 0.5 GB free, then ~$0.10/GB/month. Call it ~$0.20/month, or $0 if you
  delete old image versions.
- A **billing account with a card** must be enabled on the project — the free tier still
  requires it. You won't be charged at demo traffic, but set a budget alert (step 3) if
  you want a hard guardrail.

---

## One-time setup (your account — I can't do these)

**1. Install the gcloud CLI** (if you don't have it):
```bash
brew install --cask google-cloud-sdk
```

**2. Sign in and create a project:**
```bash
gcloud auth login
```
```bash
gcloud projects create structuralprint-app --name="StructuralPrint"
```
```bash
gcloud config set project structuralprint-app
```

**3. Enable billing** (required even for the free tier):
- Open https://console.cloud.google.com/billing , link/create a billing account, and attach
  it to the `structuralprint-app` project.
- Optional guardrail — a $1 budget alert so you're emailed if anything ever charges:
  https://console.cloud.google.com/billing/budgets

**4. Turn on the APIs the deploy uses:**
```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

---

## Build + deploy

**5. Assemble the deploy context** (from the repo root):
```bash
bash deploy/cloudrun/build.sh
```

**6. Deploy** — this uploads `build/`, builds the image on Cloud Build, and goes live:
```bash
gcloud run deploy structuralprint --source deploy/cloudrun/build --region us-central1 --allow-unauthenticated --memory 4Gi --cpu 2 --timeout 300 --concurrency 2 --cpu-boost
```
- First run asks to create an Artifact Registry repo — answer **y**.
- `--allow-unauthenticated` makes it a public URL.
- `--memory 4Gi --cpu 2` fits Torch + Demucs; `--cpu-boost` speeds the cold start.
- `--concurrency 2` keeps one analysis per instance (the pipeline serializes), and Cloud
  Run adds instances under load.
- Build takes ~8–12 min the first time (installing Torch, baking the Demucs weights).

When it finishes, gcloud prints a **Service URL** like
`https://structuralprint-xxxxx-uc.a.run.app` — that's your live, public detector.

---

## Updating later
Re-run the two commands — rebuild the context, redeploy:
```bash
bash deploy/cloudrun/build.sh && gcloud run deploy structuralprint --source deploy/cloudrun/build --region us-central1
```
(The flags from the first deploy are remembered.)

## Notes
- **Cold starts:** scaled to zero, the first request after an idle period spins the
  container up (image pull + model load), ~20–60 s. Later requests are fast. To keep it
  always warm you'd set `--min-instances 1`, but that leaves CPU running and leaves the
  free tier — don't, for a demo.
- **Upload limit** is 60 MB (set in `server.py`).
- Paste me the Cloud Build log if the build errors (the untested piece is the
  Torch/torchaudio/Demucs version set) and I'll fix the pin.
