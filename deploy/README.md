# ShopSphere purchase-scoring service

Serves the team base model — **E8**, a GRU with attention pooling over each customer's events plus
an MLP over customer facts, 25 checkpoints (5 folds × 5 seeds) — as the single source of purchase
scores for the agents and the dashboard. E8 is E7 retrained on corrected session durations
(audit A4); it replaced E7 on 23 Dec 2026 (`models/egus/README.md` §4a). The contract is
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
| Image | `docker.io/egysl/shopsphere-predict:e8_v1-limbs1` (public), service version 1.1.0, model `e8_v1` |
| Image digest | `sha256:cad72227f0037cae3f7710b05267be527b8cd8d2ab03159c2eb12b09f854216e` |
| Scoring code | `REPO_SHA=a1426dd` |
| Artifacts | Release `egus-e8-v1` |
| Size | 1 vCPU, 2 GiB, `MAX_BATCH=1000` |
| Scale | min 0, max 1 replica; scales to zero after 5 idle minutes |
| Rollback | `egysl/shopsphere-predict:e8_v1`, digest `sha256:6869547eb17ea3eb2c33a4a55d297a854c78278d9bb2157e21b2df5ef25e3579`, `REPO_SHA=47f0535`: the same model without `/whatif`, `/features`, `/uplift` and the scoring lock. A change of image tag in Azure |
| Older | `egysl/shopsphere-predict:e7_v1`, digest `sha256:e70e7774b17bb673f681d896215f990f758362b7c6918d251244b946ff3b78bf`, `REPO_SHA=12234b2`, Release `egus-e7-v1` — kept on Docker Hub |

The digest is what pins the deployment: a tag can be pushed again, a digest cannot change.

### Why these settings

- **1 vCPU / 2 GiB with `MAX_BATCH=1000`.** Measured memory: about 942 MB idle, peak 1,424 MB on a
  1,000-id batch, peak 2,472 MB on a 5,000-id batch, so the 1,000 cap is set both in Azure and as
  the image default. E8 needs the same: peak 1,439 MB on a 1,000-id batch against 1,442 MB for E7
  measured the same way. The cap covers one request, not two at once, which peaked at 2,342 MB; since
  1.1.0 the service scores one request at a time, 256 customers per batch, and peaks at 1,227 MB
  (`DEPLOYMENT.md` decision 19).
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

### Verified 27 Dec 2026 (`e8_v1-limbs1`)

`python deploy/check_service.py` with the live URL: **21 of 21 checks passed**, including two
1,000-customer requests at once with no restart. Results line by line:
[`DEPLOYMENT.md` §6](DEPLOYMENT.md#6-verification-checklist).

### Verified 23 Dec 2026 (`e8_v1`)

Every check in [`DEPLOYMENT.md` §6](DEPLOYMENT.md#6-verification-checklist) passed against the live
URL:

| Check | Result |
|---|---|
| `GET /health` | ok, 25 models, 80,000 customers, `e8_v1`; startup 0.9 s; first call 6.3 s from zero replicas |
| `GET /score/33281` | 0.99441, rank 1, 0.7 s (0.994411 in a batch: float32 rounding, see §6) |
| `GET /score/16` (no history) | 0.038468, rank 47252 — scored, not 404 |
| Unknown id / non-integer id | 404 / 422 |
| `POST /scores`, 1,001 ids | 413, confirming `MAX_BATCH=1000` is in effect |
| `POST /scores`, 1,000 ids | 200 in 10.0 s, no restart (uptime kept rising) |
| `POST /scores`, known + unknown | unknown id returned in `not_found` |
| `GET /contact-list?k=6709&fair=age` | 6,709 rows; <25 share 20.0% → 16.3%, 55+ 5.9% → 8.4%; identical to `outputs/contact_list_e8_v1_k6709_age.csv`, row for row |
| Bad `fair` / `/reasons` / `/` | 422 / 501 / redirect to `/docs` |
| Live vs `outputs/scores_e8_v1.csv`, 1,000 customers | max difference 5.0e-7. The API rounds scores to 6 decimals, so this is rounding, not drift |

`e7_v1` passed the same checks on 5 Dec (`/score/33281` 0.995062; parity max 5.0e-7).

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
python deploy/build_feature_pack.py --db shopsphere.db --bundle models/e8_v1 --out feature_pack
python deploy/build_customer_tiers.py --db shopsphere.db --out customer_tier.csv
PYTHONPATH=models/egus/src:deploy \
  BUNDLE_DIR=models/e8_v1 PACK_DIR=feature_pack SCORES_CSV=outputs/scores_e8_v1.csv \
  TIERS_CSV=customer_tier.csv \
  uvicorn app.main:app --port 8000
```

(`PYTHONPATH=models/egus/src` for the first two as well.) Building the pack and the tier file are the
only steps that need the database; both can be downloaded from the Release instead. After that the service never opens it.
The pack builder reads the bundle's `duration_fix` setting, so the same command builds the right
pack for `e7_v1` (off) or `e8_v1` (on).

Or run the image, which needs nothing local (works the same in Windows Command Prompt):

```
docker pull egysl/shopsphere-predict:e8_v1
docker run --rm -p 7860:7860 egysl/shopsphere-predict:e8_v1
```

Then open http://localhost:7860/docs.

## Building and deploying

Artifacts are **never committed** — they are published on the GitHub Release and pulled at build
time, so there is one source of truth:

| Build arg | What |
|---|---|
| `REPO_SHA` | **Required.** The commit whose `models/egus/src/shopsphere_dl` the image runs. Short or full SHA both work; the build stops with a clear message if the commit predates the deploy change, the A4 fix (PR #20) or what-if scoring (PR #24) |
| `BUNDLE_URL` | `e8_v1.zip` from Release `egus-e8-v1` — the 25 checkpoints. Must unpack to an `e8_v1/` folder; the build checks |
| `PACK_URL` | `feature_pack.zip` from the same Release. Must unpack to `feature_pack/` |
| `SCORES_URL` | `scores_e8_v1.csv` from the same Release |
| `TIERS_URL` | `customer_tier.csv` from the same Release: official loyalty tiers, for `/uplift`. Needed from service 1.1.0 |

The defaults in the Dockerfile point at `egus-e8-v1`. The `e8_v1-limbs1` image was built with:

```
docker build --build-arg REPO_SHA=a1426dd -t shopsphere-predict:e8_v1-limbs1 deploy
docker run -d --name shopsphere-check --memory=2g --memory-swap=2g -p 7860:7860 shopsphere-predict:e8_v1-limbs1
python deploy/check_service.py http://127.0.0.1:7860 && docker tag shopsphere-predict:e8_v1-limbs1 egysl/shopsphere-predict:e8_v1-limbs1 && docker push egysl/shopsphere-predict:e8_v1-limbs1
```

The last line pushes only if every check passes. `REPO_SHA` is the `main` commit the `deploy/` folder
was at, so the whole image comes from one commit.

In Windows Command Prompt, type the real commit after `REPO_SHA=`; a `<placeholder>` is read as
redirection and the command fails before Docker runs.

Azure Container Apps only runs `linux/amd64`
images; Docker Desktop on an x86 PC builds that by default.

To roll out a new image: Azure portal → the container app → **Containers** → edit, change the image
tag, save. That creates a new revision; the old one stops once the new one is healthy.

## After a retrain

The model changed from E7 to E8 on 23 Dec; any later version follows the same steps:

1. Export the new bundle and publish it on a Release. Zip each folder from its parent, so the zip
   unpacks to one top folder (`e8_v1/`, `feature_pack/`).
2. Rebuild the feature pack — **a change to the inputs, like the A4 fix, means a stale pack would
   serve the old model's features to the new weights.** The pack records the bundle's
   `duration_fix` setting, and the service refuses to start if the two disagree.
3. Regenerate `outputs/scores_<version>.csv`.
4. Build with the new `REPO_SHA` and the new Release URLs as build args, set `MODEL_VERSION` (in the
   Dockerfile or as an Azure environment variable), tag the image with the new version and push.
5. Update the expected values in `check_service.py`. Point the Azure container at
   the new tag, run it against the live URL, and record the new
   digest here.
6. Tell the AI pair the version changed.

Every response carries `model_version` so a bump is visible to anything that cached a score.

## Checks that run on startup

- Every feature-pack file is re-hashed against `manifest.json`. A mismatched artifact fails loudly
  here instead of quietly serving wrong numbers.
- `customer_tier.csv` is hashed against the value pinned in `app/pack.py`.
- The event vocabulary is asserted against the bundle's manifest, because the embedding sizes
  depend on it — the same assertion `predict.score` has always made.
- The pack's `duration_fix` setting must equal the bundle's (`check_pack_matches_bundle`). E8 reads
  10 numbers per event where E7 read 9; a pack built with the other setting would otherwise start
  and then fail every request, so the service stops at startup instead, with the reason.

`deploy/check_service.py` checks a running service, local or live, against the §6 checklist.
`deploy/test_service.py` holds 44 tests, including both parity checks, the pack/bundle check and the
scoring lock. The commands and settings to run all of them:
[`models/egus/README.md` §3b](../models/egus/README.md#3b-running-every-test).

## Known limits

- **Cold start.** After 5 idle minutes the service scales to zero, and the next request starts a
  container first: 11.5 s on 1.1.0 (one measurement, 28 Dec) against 6.3 s on `e8_v1`. Before a demo, set min replicas to 1 for the session and back to 0 afterwards —
  a 2-hour demo uses 2 of the ~50 free hours.
- **No stored logs.** Express doesn't support Azure Monitor logging, so only the live log stream is
  available; there is no history to look back on after a failure. Log Analytics can be enabled on
  the Express environment if that is ever needed.
- **Single-customer latency is under 1 s**, nearly all of it pandas work in building one row's
  features, not the network. A 1,000-id batch takes 9–10 s. Fine for a demo and for the
  dashboard; it is not a high-throughput service. Bulk work should read the scores file.
- **A scikit-learn `InconsistentVersionWarning` prints at startup.** E8's preprocessors were pickled
  under scikit-learn 1.6.1 on Kaggle and the image pins 1.9.1. Checked: rescoring all 80,000
  customers under 1.9.1 moved no score by more than 3e-8 and left the rank order identical
  (`DEPLOYMENT.md` §7).
- **`/reasons` returns 501.** Whether the AI pair's W2 explanations replace it is still a proposal
  (`DEPLOYMENT.md` §9).
- **`/uplift` returns random numbers**, marked as a dummy, until the W3 model exists.
- **Do not compute precision@k from the score table.** Scores for the 64,000 training customers are
  optimistically biased — 20 of the 25 models saw each of them. Only the 16,000 test customers are
  clean. The honest figures are the out-of-fold ones in `models/egus/results/metrics.json`.
