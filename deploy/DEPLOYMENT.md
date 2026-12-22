# Deploying the scoring service — process, decisions and checks

How the E7 scoring service got from the model bundle to a public URL, what was decided along the
way and why, what went wrong and how it was fixed, and the checklist for every redeploy. For what
the service is and how to run it, see [`README.md`](README.md); for the API contract, see
[`docs/specs/scoring_interface.md`](../docs/specs/scoring_interface.md).

The target is the PR2 Deployment/Hosting A band: *"Model is deployed remotely without issues"*
(Guidebook, PR2 rubric, p.14).

**Live:** https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io
(`/docs` for the API page) — model `e7_v1`.

## 1. Using the model

Anyone on the team can use the model. There is nothing to sign up for: no Azure account, no key.
The three ways below give the same model and the same numbers.

### A. Call the live API

What the agents and the dashboard use for the demo.

```python
import requests

BASE = "https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io"

# one customer
requests.get(f"{BASE}/score/33281", timeout=60).json()
# {'customer_id': 33281, 'score': 0.995062, 'rank': 1, 'model_version': 'e7_v1'}

# up to 1,000 customers at once
requests.post(f"{BASE}/scores", json={"customer_ids": [33281, 16, 1]}, timeout=120).json()

# a contact list of 6,709 customers, balanced by age
requests.get(f"{BASE}/contact-list", params={"k": 6709, "fair": "age"}, timeout=120).json()
```

To try it without code, open `/docs` in a browser and use **Try it out** on any endpoint.

### B. Read the scores file

`outputs/scores_e7_v1.csv` holds all 80,000 scores, with columns `customer_id`, `score` and `rank`:
the same numbers the API serves. The spec has the agents read this file by default, so their work
never depends on the service being up. For tables and bulk work it is also faster.

```python
import pandas as pd
scores = pd.read_csv("outputs/scores_e7_v1.csv")
```

### C. Run the model on your own machine

The same container that runs on Azure, on your laptop. Useful for development without using the
free Azure hours, and as the fallback if the network fails on demo day.

**You need** Docker Desktop (on Windows, with the WSL 2 backend), about 2.5 GB of free disk and
about 2 GB of free memory. Nothing else: the image carries the 25 models, the feature pack and the
score table.

1. Start Docker Desktop and wait until it shows **Engine running**. If `docker` later says it
   cannot connect to the Docker API, this is the step that was missed.
2. Download the image (about 520 MB; only needed once per model version):

   ```
   docker pull egysl/shopsphere-predict:e7_v1
   ```

3. Start it. `-e MAX_BATCH=1000` gives the same 1,000-id batch limit as the live service; the
   `e7_v1` image was built before that became the default, so without it the local limit is 5,000:

   ```
   docker run --rm -p 7860:7860 -e MAX_BATCH=1000 egysl/shopsphere-predict:e7_v1
   ```

   It is ready when the terminal prints a line starting `ready:`, about a second after it starts.
4. Open http://localhost:7860/health — it should show `"status":"ok"` and `"models_loaded":25`.
   Then http://localhost:7860/docs for the API page. In code, use
   `BASE = "http://localhost:7860"` with the examples in A.
5. Stop it with **Ctrl+C** in the terminal.

If port 7860 is already taken, use `-p 8000:7860` and `http://localhost:8000` instead. On an
Apple-silicon Mac the image runs under emulation, which is slower but works. To run from the source
code instead of the image, see [`README.md` → Running it locally](README.md#running-it-locally);
that route needs the database to build the feature pack.

### Things to know

1. **The first call after a quiet spell takes about 6 seconds.** The live service scales to zero
   after 5 idle minutes and has to start again. Use a timeout of at least 60 seconds, as above.
2. **`/scores` takes at most 1,000 ids.** A larger request gets a 413 error. Split it into chunks,
   or read the scores file.
3. **Store `model_version` with every score you keep.** It changes to `e8_v1` after the retrain,
   and every response carries it, so old and new scores never get mixed up.
4. **Don't poll the live API.** Each call keeps the service awake for 5 minutes, so a dashboard that
   refreshes every few seconds would keep it running all day, use up the roughly 50 free hours a
   month, and then draw on the Azure credit that pays for it. Build tables from the scores file;
   use the API for single lookups and the live demo. A local copy (C) has no such limit.

And two for specific agents:

- **Analytics:** never calculate precision@k, AUC or PR-AUC from these scores. They average all 25
  models, and 20 of them saw each of the 64,000 training customers, so the numbers come out too
  good. The honest figures are the out-of-fold ones in `models/egus/results/metrics.json`.
- **Compliance:** `/reasons/{customer_id}` returns 501 ("not yet") until Week 12.

## 2. Timeline

| Date | What happened |
|---|---|
| 24 Nov 2026 | Measured the bundle and database; chose real inference in the container, a frozen feature pack and a precomputed score table (§3, decisions 1–4) |
| 27 Nov | Service built and measured: feature pack 18.6 MB, startup 0.6 s, parity checks passing |
| 3 Dec | Merged into `main`: interface spec, `predict.py` change, service and Dockerfile (PR #13); build fix for short commit SHAs (PR #14); `/` redirects to `/docs` (PR #15) |
| 5 Dec | Deployed to Azure Container Apps, Hugging Face having been dropped once Docker Spaces turned out to be paid; every verification check passed; deploy docs updated for Azure (PR #16) |
| 22 Dec | Spec corrected to match the running service (PR #17); live service rechecked |
| Next | E8 redeploy after the A4 data fix (§9) |

## 3. Decisions

Each decision records what else was considered and the evidence it rests on.

### Service design

1. **Run the real model, not a lookup table.** The container holds all 25 PyTorch checkpoints
   (5 folds × 5 seeds) and runs them on every `/score` and `/scores` request. A CSV behind an API
   would not be a deployed model. It calls the same `predict.score` function as the evaluation, so
   a deployed score is the reported score, not a second implementation of it.
2. **Freeze the model's inputs into a feature pack instead of shipping the database.** The data is a
   fixed snapshot at 30 Sep 2024 and no new customers arrive, so every input can be computed once.
   The pack is 18.6 MB against a 258 MB database that the team rule keeps out of the repo. Pack and
   database agree to 9.3e-10. This is right only because the snapshot is fixed; a live system with
   new customers would need a feature store.
3. **Load the 25 models once, at startup.** Loading them per request was the whole 2.99 s cost of
   scoring one customer. Startup takes 0.6 s (0.8 s on Azure).
4. **Precomputed table for ranks and contact lists; live inference for scores.** Scoring all 80,000
   customers takes about 12 minutes, too slow per request. `/contact-list` and the `rank` field read
   `outputs/scores_e7_v1.csv`; `/score` and `/scores` run the models.
5. **Artifacts from the GitHub Release, code pinned by commit, dependencies pinned by version.**
   Weights, pack and score table are pulled at build time from Release `egus-e7-v1`, never
   committed. `REPO_SHA` fixes which `shopsphere_dl` code the image runs. Versions are pinned
   because each fold's preprocessor is a pickled scikit-learn object, and unpickling across versions
   can change a score without raising an error.
6. **Score customers with no history; answer "not yet" for reasons.** The 6,455 customers (8%) with
   no sessions or orders get a score from the model's learned start token rather than a 404.
   `/reasons` returns 501 until Week 12, because the endpoint is planned, not missing.

### Hosting

7. **Azure Container Apps, not Hugging Face.** The plan of 24 Nov was a Hugging Face Docker Space;
   Docker Spaces turned out to be paid. The free tiers of Render and Koyeb are 512 MB, and the
   service needs about 942 MB idle. Azure for Students needs no card, includes US$100 of credit, and
   Container Apps has a monthly free grant of 180,000 vCPU-seconds, 360,000 GiB-seconds and 2 million
   requests — about 50 hours at our size.
8. **Image on Docker Hub, pulled with a read-only token.** `egysl/shopsphere-predict` is public, so
   teammates can `docker pull` it. Azure still signs in to pull it, because anonymous Docker Hub
   pulls are rate-limited per IP address and Azure's outbound addresses are shared. The token is
   public-repo read-only and is stored only in Azure, never in this repo. GitHub Container Registry
   would have worked the same way; Docker Hub was already in the plan.
9. **Region: Malaysia West.** Azure for Students limits each subscription to five regions. Southeast
   Asia (Singapore) was refused with `RequestDisallowedByAzure`. The policy assignment, read in Cloud
   Shell with `az policy assignment list --disable-scope-strict-match`, allows UAE North, Japan East,
   Malaysia West, Korea Central and East Asia. Malaysia West is the closest to Singapore. Network
   distance barely matters: one score takes about 0.6 s, almost all of it building features.
10. **1 vCPU / 2 GiB, with batches capped at 1,000.** Measured memory: about 942 MB idle, peak
    1,424 MB on a 1,000-id batch, peak 2,472 MB on a 5,000-id batch — past 2 GiB. So `MAX_BATCH=1000`
    is set in Azure and as the image default. A 2 vCPU / 4 GiB container would halve the free hours
    to about 25; bulk work should read the scores file instead.
11. **Scale between 0 and 1 replicas, with a budget alert.** At zero replicas idle time costs
    nothing; the cap of 1 stops a traffic spike from burning the grant (the portal default is 10). A
    US$5 monthly budget alerts at 80% and 100%. If the credit ever runs out, Azure for Students
    disables the subscription rather than billing anyone.
12. **Express environment, no stored logs.** The portal created the environment in the Container Apps
    Express tier, generally available since September 2026 and billed like the Consumption plan.
    Express does not support Azure Monitor as a log destination, so the environment keeps no logs;
    the live log stream still works. Log Analytics can be added if history is ever needed.
13. **Deploy by hand, not from GitHub automatically.** Azure's continuous-deployment option would add
    a GitHub Actions workflow to this shared repo and build images outside our control. Every
    deploy is a deliberate push of a tested image.
14. **Public API with no bulk endpoint.** Anyone with the link can use it, which is what lets an
    assessor see it work. Nothing returns all 80,000 rows in one call: `/scores` is capped at 1,000
    ids and `/contact-list` at k = 50,000.

## 4. First-time setup on Azure (5 Dec)

Recorded so the deployment can be rebuilt from scratch.

| Where | Setting |
|---|---|
| Basics | Subscription Azure for Students · resource group `shopsphere-rg` · app `shopsphere-predict` · source: container image · region Malaysia West |
| Environment | `shopsphere-env` · zone redundancy off · Consumption profile only (no dedicated profile) · logs: don't save · public network access on · no virtual network |
| Container | Docker Hub, private login: server `docker.io`, user `egysl`, read-only token · image `egysl/shopsphere-predict:e7_v1` · 1 CPU, 2 Gi · env `MAX_BATCH=1000` · no command override |
| Ingress | Enabled · traffic from anywhere · HTTP · insecure connections off · target port **7860** |
| Scale (after creation) | Min 0, max 1 replicas · cooldown 300 s · HTTP scale rule |
| Cost Management | Budget US$5 monthly, alerts at Actual 80% and 100% |

Image `egysl/shopsphere-predict:e7_v1`, digest
`sha256:e70e7774b17bb673f681d896215f990f758362b7c6918d251244b946ff3b78bf`, built from
`REPO_SHA=12234b2`. The digest equals the ID of the image built and tested locally, so the deployed
image is the tested one.

## 5. Redeploying a new model version

1. Follow [`README.md` → After a retrain](README.md#after-a-retrain), steps 1–4: publish the new
   bundle, rebuild the feature pack, regenerate `outputs/scores_<version>.csv`, then build, test
   locally at `http://localhost:7860/health`, tag `egysl/shopsphere-predict:<version>` and push.
2. Record the digest of the pushed image:
   `docker inspect --format "{{index .RepoDigests 0}}" egysl/shopsphere-predict:<version>`
3. Azure portal → Container Apps → `shopsphere-predict` → **Containers** → edit the container: change
   the image tag and, unless the Dockerfile sets it, `MODEL_VERSION`. Saving creates a new revision.
   Some Express settings are in the separate interface at containerapps.azure.com.
4. Run the checklist in §6 against the live URL. The expected scores and ranks change with the
   model, so take them from the new scores file.
5. Record the version, digest and results in `README.md` and in §2 here, then tell the three agent
   owners the version changed. Every response carries `model_version`, so cached scores can be
   spotted.
6. Re-measure memory on a 1,000-id batch if the feature pack grew. The limit is 2 GiB.

Before a live demo, set min replicas to 1 an hour beforehand and back to 0 afterwards. A two-hour
demo uses two of the roughly 50 free hours.

## 6. Verification checklist

Run after every deploy. Expected values are for `e7_v1`.

| Check | Expected | 5 Dec result |
|---|---|---|
| `GET /health` | status ok, `models_loaded` 25, `customers` 80000, current `model_version` | ok, 25, 80000, `e7_v1`; startup 0.8 s |
| `GET /score/33281` (top customer) | score ≈ 0.995062, rank 1 | 0.995062, rank 1 |
| `GET /score/16` (no history) | scored, not 404: ≈ 0.037538, rank 47613 | 0.037538, rank 47613 |
| `GET /score/999999` / `GET /score/abc` | 404 / 422 | 404 / 422 |
| `POST /scores`, 1,001 ids | 413 — proves `MAX_BATCH=1000` is live (the code default is 5,000) | 413 |
| `POST /scores`, exactly 1,000 ids | 200, and `/health` uptime still rising afterwards (no out-of-memory restart) | 200 in 9.1 s; uptime 30.6 → 41.9 s |
| `POST /scores`, known ids + one unknown | known ids scored, unknown in `not_found` | as expected |
| `GET /contact-list?k=6709&fair=age`, alpha 0 then 1 | 6,709 rows; age shares shift (<25 ≈ 20.2% → 16.3%, 55+ ≈ 5.8% → 8.4%); `unknown` group present | 20.15% → 16.31%, 5.83% → 8.38%; all six bands within 0.05 pt |
| `GET /contact-list?k=10&fair=bogus` | 422 | 422 |
| `GET /reasons/33281` | 501 | 501 |
| `GET /` | redirects to `/docs` | redirects |
| Live scores vs the scores file, 1,000 customers | max difference < 1e-5 | max 5.0e-7 — the API rounds to 6 decimals |

Two notes on the evidence:

- **The score difference is the parity evidence; rank agreement is not.** `/score` reads `rank` from
  the same table it would be compared with, so a rank check against that file cannot fail.
- **Never compute precision@k from the scores file.** It averages all 25 models, and 20 of them saw
  each of the 64,000 training customers. The honest figures are the out-of-fold ones in
  `models/egus/results/metrics.json`.

Spot checks since: 22 Dec, `/health` ok with `e7_v1` (6.4 s from a cold start) and `/score/33281`
0.995062, rank 1.

## 7. Problems hit and how they were fixed

| Problem | Cause | Fix |
|---|---|---|
| First parity check showed a 0.112 gap | Compared the 25-model bundle with out-of-fold scores, which come from the one fold model that never saw each customer — different quantities | Compare each customer against its own fold's five models: max 2.45e-4, threshold 1e-3. Automated in `test_service.py` |
| Build failed when given a short commit SHA | GitHub names the source tarball's folder after the full 40-character SHA | Extract with `--strip-components=1` (PR #14) |
| `/` returned 404, so the working service looked broken | No route at `/` | Redirect `/` to `/docs`; 12th test added (PR #15) |
| Hugging Face plan no longer free | Docker Spaces became paid | Moved to Azure (decision 7) |
| `RequestDisallowedByAzure` in Southeast Asia | Azure for Students region policy | Read the allowed list from the policy assignment; used Malaysia West (decision 9) |
| First Azure deployment failed: `ExpressAzureMonitorLogDestNotSupported` | Azure Monitor chosen as the log destination on an Express environment | Logs set to "don't save" (decision 12) |
| Express described as "preview" in our first notes | Microsoft's documentation pages still carried an old preview banner | Checked the announcement: generally available since 23 Sep 2026 |
| "0 rank mismatches" first reported as parity evidence | Rank comes from the same table | Dropped; only the score difference counts (§6) |
| Spec disagreed with the running service | It listed a `model_version` column the scores file never had, a `built` field `/health` never returned, and no `fair=region` | Spec corrected (PR #17) |

## 8. What we would not trust in production

- **The score table is a second copy of the model's output.** If someone redeploys with a stale
  scores file, ranks and contact lists go wrong while live scores stay right. A test catches it, but
  only if it is run. Better: compute the table on first boot and cache it.
- **No log history.** If the service failed overnight there would be no record of why.
- **No authentication or rate limiting.** Acceptable for a public demo with pseudonymous ids; not
  for real customer data.
- **One replica and a cold start.** About 6 s for the first request after idle, and no second
  replica if the first fails.
- **Manual deploys.** The checklist only protects a deploy if someone runs it.
- **The feature pack only works for a frozen snapshot.** New customers or new events would need the
  inputs computed at request time.
- **The registry token can expire.** If it does, the next image pull fails. Check its expiry on Docker
  Hub before the Final.

## 9. Still open

- **E8 redeploy.** The A4 fix (blank the 1,484 session durations the database caps at 4 hours, and
  add a missing-value flag), retrain, and redeploy as `e8_v1` using §5.
- At that rebuild, update the Hugging Face comment on `/` and the "GRU + MLP" docstring in
  `app/main.py`, and the "Space page" docstring in `test_service.py`. They are left until then
  because changing `main.py` means rebuilding the image.
- `/reasons` (Week 12), needed by the Compliance agent's audit log.
