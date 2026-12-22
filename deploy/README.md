# ShopSphere purchase-scoring service

Serves the team base model — **E7**, a GRU with attention pooling over each customer's events plus
an MLP over customer facts, 25 checkpoints (5 folds × 5 seeds) — as the single source of purchase
scores for the three agents and the dashboard. The contract is
[`docs/specs/scoring_interface.md`](../docs/specs/scoring_interface.md); this is its
implementation.

How it was deployed, the decisions behind it, the problems hit along the way and the checklist
for every redeploy: [`DEPLOYMENT.md`](DEPLOYMENT.md).

## Where it runs

**https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io** — open
`/docs` for the interactive API page. Calling it needs no Azure account.

| | |
|---|---|
| Host | Azure Container Apps, express environment, region Malaysia West (Azure for Students) |
| Image | `docker.io/egysl/shopsphere-predict:e7_v1` (public) |
| Image digest | `sha256:e70e7774b17bb673f681d896215f990f758362b7c6918d251244b946ff3b78bf` |
| Scoring code | `REPO_SHA=12234b2` |
| Size | 1 vCPU, 2 GiB, `MAX_BATCH=1000` |
| Scale | min 0, max 1 replica; scales to zero after 5 idle minutes |

The digest is what pins the deployment: a tag can be pushed again, a digest cannot change. It is
the same ID as the locally built and tested image, so the deployed image is the tested one.

### Why these settings

- **1 vCPU / 2 GiB with `MAX_BATCH=1000`.** Measured memory: about 942 MB idle, peak 1,424 MB on a
  1,000-id batch, peak 2,472 MB on a 5,000-id batch. 2 GiB is safe only with the 1,000 cap, so the
  cap is set both in Azure and as the image default.
- **Min 0, max 1 replica.** The Container Apps free grant is 180,000 vCPU-seconds and 360,000
  GiB-seconds a month, about 50 hours at this size. Scaling to zero means idle time costs nothing;
  max 1 caps what a traffic spike could spend. A US$5 budget alert is the backstop.
- **Malaysia West.** Azure for Students allows five regions per subscription, which vary by
  account. This one allows UAE North, Japan East, Malaysia West, Korea Central and East Asia;
  Southeast Asia was refused with `RequestDisallowedByAzure`. Malaysia West is the closest to
  Singapore.
- **Docker Hub, pulled with a read-only token.** Anonymous Docker Hub pulls are rate-limited per IP
  address and Azure shares outbound IPs, so Azure pulls as a signed-in user. The token is
  public-repo read-only and is stored only in Azure — never in this repo.
- **Express environment.** The portal created the environment in Container Apps' Express tier,
  generally available since September 2026 and billed like the Consumption plan, with the same
  free grant. It supports everything the service uses (HTTP ingress, private-registry login,
  scale to zero, environment variables) but not Azure Monitor logging, so the environment keeps
  no logs. The live log stream still works.

### Verified 5 Dec 2026

Every row of the handover verification table passed against the live URL:

| Check | Result |
|---|---|
| `GET /health` | ok, 25 models, 80,000 customers, `e7_v1`; startup 0.8 s |
| `GET /score/33281` | 0.995062, rank 1, 0.7 s |
| `GET /score/16` (no history) | 0.037538, rank 47613 — scored, not 404 |
| Unknown id / non-integer id | 404 / 422 |
| `POST /scores`, 1,001 ids | 413, confirming `MAX_BATCH=1000` is in effect |
| `POST /scores`, 1,000 ids | 200 in 9.1 s, no restart (uptime kept rising) |
| `POST /scores`, known + unknown | unknown id returned in `not_found` |
| `GET /contact-list?k=6709&fair=age` | 6,709 rows; <25 share 20.15% → 16.31%, 55+ 5.83% → 8.38% |
| Bad `fair` / `/reasons` / `/` | 422 / 501 / redirect to `/docs` |
| Live vs `outputs/scores_e7_v1.csv`, 1,000 customers | max difference 5.0e-7. The API rounds scores to 6 decimals, so this is rounding, not drift |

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

From the repo root, with the database (only needed to build the pack):

```bash
python deploy/build_feature_pack.py --db shopsphere.db --bundle models/e7_v1 --out feature_pack
PYTHONPATH=models/egus/src:deploy \
  BUNDLE_DIR=models/e7_v1 PACK_DIR=feature_pack SCORES_CSV=outputs/scores_e7_v1.csv \
  uvicorn app.main:app --port 8000
```

Building the pack is the only step that needs the database. After that the service never opens it.

Or run the image, which needs nothing local (works the same in Windows Command Prompt):

```
docker pull egysl/shopsphere-predict:e7_v1
docker run --rm -p 7860:7860 egysl/shopsphere-predict:e7_v1
```

Then open http://localhost:7860/docs.

## Building and deploying

Artifacts are **never committed** — they are published on the GitHub Release and pulled at build
time, so there is one source of truth:

| Build arg | What |
|---|---|
| `REPO_SHA` | **Required.** The commit whose `models/egus/src/shopsphere_dl` the image runs. Short or full SHA both work; the build stops with a clear message if the commit predates the deploy change |
| `BUNDLE_URL` | `e7_v1.zip` — the 25 checkpoints |
| `PACK_URL` | `feature_pack.zip` |
| `SCORES_URL` | `scores_e7_v1.csv` |

```
docker build --build-arg REPO_SHA=12234b2 -t shopsphere-predict:e7_v1 deploy
docker run --rm -p 7860:7860 shopsphere-predict:e7_v1
docker tag shopsphere-predict:e7_v1 egysl/shopsphere-predict:e7_v1
docker push egysl/shopsphere-predict:e7_v1
```

Check `http://localhost:7860/health` before pushing. Azure Container Apps only runs `linux/amd64`
images; Docker Desktop on an x86 PC builds that by default.

To roll out a new image: Azure portal → the container app → **Containers** → edit, change the image
tag, save. That creates a new revision; the old one stops once the new one is healthy.

## After a retrain

The model changes at least twice before PR2 (Week 8, Week 13). Each time:

1. Export the new bundle and publish it on a Release.
2. Rebuild the feature pack — **the A4 fix changes the inputs, so a stale pack would serve the old
   model's features to the new weights.**
3. Regenerate `outputs/scores_<version>.csv`.
4. Build with the new `REPO_SHA` and the new Release URLs as build args, set `MODEL_VERSION` (in the
   Dockerfile or as an Azure environment variable), tag the image with the new version and push.
5. Point the Azure container at the new tag, rerun the verification checks, and record the new
   digest here.
6. Tell the three agent owners the version changed.

Every response carries `model_version` so a bump is visible to anything that cached a score.

## Checks that run on startup

- Every feature-pack file is re-hashed against `manifest.json`. A mismatched artifact fails loudly
  here instead of quietly serving wrong numbers.
- The event vocabulary is asserted against the bundle's manifest, because the embedding sizes
  depend on it — the same assertion `predict.score` has always made.

`deploy/test_service.py` holds 12 tests, including both parity checks.

## Known limits

- **Cold start.** After 5 idle minutes the service scales to zero, and the next request starts a
  container first. Before a demo, set min replicas to 1 for the session and back to 0 afterwards —
  a 2-hour demo uses 2 of the ~50 free hours.
- **No stored logs.** Express doesn't support Azure Monitor logging, so only the live log stream is
  available; there is no history to look back on after a failure. Log Analytics can be enabled on
  the Express environment if that is ever needed.
- **Single-customer latency is under 1 s**, nearly all of it pandas work in building one row's
  features, not the network. A 1,000-id batch takes about 9 s. Fine for a demo and for the
  dashboard; it is not a high-throughput service. Bulk work should read the scores file.
- **`/reasons` returns 501** until Week 12. The Compliance agent needs it for the W9 audit log.
- **Do not compute precision@k from the score table.** Scores for the 64,000 training customers are
  optimistically biased — 20 of the 25 models saw each of them. Only the 16,000 test customers are
  clean. The honest figures are the out-of-fold ones in `models/egus/results/metrics.json`.
