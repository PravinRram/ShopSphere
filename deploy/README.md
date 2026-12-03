---
title: ShopSphere Predict
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ShopSphere purchase-scoring service

Serves the team base model — **E7**, a GRU + MLP over 25 checkpoints (5 folds × 5 seeds) — as the
single source of purchase scores for the three agents and the dashboard. The contract is
[`docs/specs/scoring_interface.md`](../docs/specs/scoring_interface.md); this is its
implementation.

This folder **is** the Hugging Face Space. Pushing its contents to the Space repo deploys it.

## It runs the real model

The container holds the 25 PyTorch checkpoints and runs inference per request. It is not a lookup
table in front of a CSV. Two things make that possible without shipping the 258 MB database:

- **The feature pack.** `build_feature_pack.py` freezes everything the model reads — the static
  feature rows and the event store — into 18.6 MB. This is sound because the snapshot is fixed at
  30 Sep 2024 and no new customers arrive, so no input can change.
- **Models loaded once.** `predict.load_models` is called at startup. Loading them per request
  costs ~3 s, which is the entire cost of scoring one customer.

The precomputed score table is used for exactly two things: the global `rank` returned next to a
live score, and `/contact-list`, which needs all 80,000 scores to allocate a list. Both agree with
live inference to about 1e-9.

Scoring goes through `shopsphere_dl.predict.score`, the same function the command line and the
evaluation use, so a deployed score is the number that was reported — not a reimplementation of it.

## Running it locally

```bash
python deploy/build_feature_pack.py --db shopsphere.db --bundle models/e7_v1 --out feature_pack
PYTHONPATH=models/egus/src:deploy \
  BUNDLE_DIR=models/e7_v1 PACK_DIR=feature_pack SCORES_CSV=outputs/scores_e7_v1.csv \
  uvicorn app.main:app --port 8000
```

Building the pack is the only step that needs the database. After that the service never opens it.

## Deploying

Artifacts are **never committed** — they are published on the GitHub Release and pulled at build
time, so there is one source of truth:

| Build arg | What |
|---|---|
| `REPO_SHA` | **Required.** The commit whose `models/egus/src/shopsphere_dl` the image runs. Short or full SHA both work; the build stops with a clear message if the commit predates the deploy change |
| `BUNDLE_URL` | `e7_v1.zip` — the 25 checkpoints |
| `PACK_URL` | `feature_pack.zip` |
| `SCORES_URL` | `scores_e7_v1.csv` |

```bash
docker build --build-arg REPO_SHA=$(git rev-parse HEAD) -t shopsphere-predict deploy/
docker run -p 7860:7860 shopsphere-predict
```

On the Space, set `REPO_SHA` under Settings → Variables. Pinning it means the service cannot
silently drift from the code that produced the reported numbers.

## After a retrain

The model changes at least twice before PR2 (Week 8, Week 13). Each time:

1. Export the new bundle and publish it on a Release.
2. Rebuild the feature pack — **the A4 fix changes the inputs, so a stale pack would serve the old
   model's features to the new weights.**
3. Regenerate `outputs/scores_<version>.csv`.
4. Bump `MODEL_VERSION` and rebuild with the new `REPO_SHA`.
5. Tell the three agent owners the version changed.

Every response carries `model_version` so a bump is visible to anything that cached a score.

## Checks that run on startup

- Every feature-pack file is re-hashed against `manifest.json`. A mismatched artifact fails loudly
  here instead of quietly serving wrong numbers.
- The event vocabulary is asserted against the bundle's manifest, because the embedding sizes
  depend on it — the same assertion `predict.score` has always made.

## Known limits

- **Single-customer latency is about 1 s**, nearly all of it pandas work in building one row's
  features, not the network. Fine for a demo and for the dashboard; it is not a high-throughput
  service.
- **`/reasons` returns 501** until Week 12. The Compliance agent needs it for the W9 audit log.
- **Do not compute precision@k from the score table.** Scores for the 64,000 training customers are
  optimistically biased — 20 of the 25 models saw each of them. Only the 16,000 test customers are
  clean. The honest figures are the out-of-fold ones in `models/egus/results/metrics.json`.
