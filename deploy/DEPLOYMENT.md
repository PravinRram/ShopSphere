# Deploying the scoring service — process, decisions and checks

How the scoring service got from the model bundle to a public URL — first as E7 (5 Dec 2026), then
as E8 (23 Dec), then with the what-if and uplift endpoints (27 Dec) — what was decided along the way and why, what went wrong and how it was fixed, and
the checklist for every redeploy. For what
the service is and how to run it, see [`README.md`](README.md); for the API contract, see
[`docs/specs/scoring_interface.md`](../docs/specs/scoring_interface.md).

The target is the PR2 Deployment/Hosting A band: *"Model is deployed remotely without issues"*
(Guidebook, PR2 rubric, p.14).

**Live:** https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io
(`/docs` for the API page) — model `e8_v1` since 23 Dec 2026 (`e7_v1` before that), service version 1.1.0
since 27 Dec.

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
# {'customer_id': 33281, 'score': 0.99441, 'rank': 1, 'model_version': 'e8_v1'}

# up to 1,000 customers at once
requests.post(f"{BASE}/scores", json={"customer_ids": [33281, 16, 1]}, timeout=120).json()

# a contact list of 6,709 customers, balanced by age
requests.get(f"{BASE}/contact-list", params={"k": 6709, "fair": "age"}, timeout=120).json()
```

To try it without code, open `/docs` in a browser and use **Try it out** on any endpoint.

### B. Read the scores file

`outputs/scores_e8_v1.csv` holds all 80,000 scores, with columns `customer_id`, `score` and `rank`:
the same numbers the API serves. The spec has the agents read this file by default, so their work
never depends on the service being up. For tables and bulk work it is also faster. The E7 file,
`outputs/scores_e7_v1.csv`, stays in the repo so nothing built on it breaks.

```python
import pandas as pd
scores = pd.read_csv("outputs/scores_e8_v1.csv")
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
   docker pull egysl/shopsphere-predict:e8_v1
   ```

3. Start it. The `e8_v1` image has the same 1,000-id batch limit as the live service built in:

   ```
   docker run --rm -p 7860:7860 egysl/shopsphere-predict:e8_v1
   ```

   (The older `e7_v1` image predates that default; run it with `-e MAX_BATCH=1000`, or its local
   limit is 5,000.)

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

1. **The first call after a quiet spell is slow: 11.5 seconds when timed on 28 Dec** (one
   measurement, service 1.1.0). The live service scales to zero after 5 idle minutes and has to
   start again. Use a timeout of at least 60 seconds, as above.
2. **`/scores` takes at most 1,000 ids.** A larger request gets a 413 error. Split it into chunks,
   or read the scores file.
3. **Store `model_version` with every score you keep.** It changed from `e7_v1` to `e8_v1` on
   23 Dec, and every response carries it, so old and new scores never get mixed up.
4. **Don't poll the live API.** Each call keeps the service awake for 5 minutes, so a dashboard that
   refreshes every few seconds would keep it running all day, use up the roughly 50 free hours a
   month, and then draw on the Azure credit that pays for it. Build tables from the scores file;
   use the API for single lookups and the live demo. A local copy (C) has no such limit.

And two for specific users:

- **Dashboard (W6):** never calculate precision@k, AUC or PR-AUC from these scores. They average all 25
  models, and 20 of them saw each of the 64,000 training customers, so the numbers come out too
  good. The honest figures are the out-of-fold ones in `models/egus/results/metrics.json`.
- **Audit log (W9):** `/reasons/{customer_id}` returns 501. The proposal is that the reason each customer was
  selected comes from the AI pair's W2 explanations; not yet agreed with them (§9).

## 2. Timeline

| Date | What happened |
|---|---|
| 24 Nov 2026 | Measured the bundle and database; chose real inference in the container, a frozen feature pack and a precomputed score table (§3, decisions 1–4) |
| 27 Nov | Service built and measured: feature pack 18.6 MB, startup 0.6 s, parity checks passing |
| 3 Dec | Merged into `main`: interface spec, `predict.py` change, service and Dockerfile (PR #13); build fix for short commit SHAs (PR #14); `/` redirects to `/docs` (PR #15) |
| 5 Dec | Deployed to Azure Container Apps, Hugging Face having been dropped once Docker Spaces turned out to be paid; every verification check passed; deploy docs updated for Azure (PR #16) |
| 22 Dec | Spec corrected to match the running service (PR #17); live service rechecked |
| 23 Dec | A4 data fix merged behind a setting (PR #20); E8 trained on Kaggle and adopted, a tie with E7 (PR #21) |
| 23 Dec | Deploy changes for E8 merged (PR #22, `47f0535`); Release `egus-e8-v1` published, with the bundle zip repacked (§7); image `e8_v1` built from `REPO_SHA=47f0535`, tested locally and pushed; Azure switched to `e8_v1`; every verification check passed (§6) |
| 25 Dec | What-if scoring, the feature contract and the uplift contract merged (PR #24) |
| 25–27 Dec | `/whatif`, `/features`, `/uplift` and the scoring lock merged (PR #25, #26); `customer_tier.csv` added to Release `egus-e8-v1` |
| 27 Dec | Image `e8_v1-limbs1` built from `REPO_SHA=a1426dd`, checked locally (21 of 21) and pushed; Azure switched; live check 21 of 21 (§6) |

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
   scoring one customer. Startup takes 0.6 s (0.8 s on Azure for E7, 0.9 s for E8).
4. **Precomputed table for ranks and contact lists; live inference for scores.** Scoring all 80,000
   customers takes about 12 minutes, too slow per request. `/contact-list` and the `rank` field read
   the model's scores file (now `outputs/scores_e8_v1.csv`); `/score` and `/scores` run the models.
5. **Artifacts from the GitHub Release, code pinned by commit, dependencies pinned by version.**
   Weights, pack and score table are pulled at build time from the model's Release (`egus-e7-v1`,
   now `egus-e8-v1`), never committed. `REPO_SHA` fixes which `shopsphere_dl` code the image
   runs. Versions are pinned
   because each fold's preprocessor is a pickled scikit-learn object, and unpickling across versions
   can change a score without raising an error.
6. **Score customers with no history; answer 501 for reasons.** The 6,455 customers (8%) with
   no sessions or orders get a score from the model's learned start token rather than a 404.
   `/reasons` returns 501. It was planned for this service; since the AI pair builds the W2 explanations,
   the proposal is that reasons come from them instead (§9). The 501 message in 1.1.0 already says
   so, ahead of that agreement.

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
    to about 25; bulk work should read the scores file instead. (The cap covers one request at a time
    only; decision 19 adds the rest.)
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

### Added for E8 (23 Dec)

15. **Refuse to start on a feature pack built for a different bundle.** E8 reads 10 numbers per
    event where E7 read 9, and treats the 1,484 capped session durations as missing. A pack built
    with the other setting would start normally and then fail every request on the width check in
    `predict.score` — on Azure, with no stored logs, that looks like a broken service. So
    `build_feature_pack.py` takes the setting from the bundle's manifest and records it in the
    pack's, and `check_pack_matches_bundle` stops the service at startup, once, with the reason.
    Tested both ways in `test_service.py`.
16. **Fail the build, not the startup, on a wrong input.** The Dockerfile stops with a reason if
    `REPO_SHA` predates the A4 fix (PR #20) or a release zip does not unpack to one top folder
    (`e8_v1/`, `feature_pack/`). Both mistakes would otherwise build a working-looking image that
    dies when Azure starts it, where there are no stored logs to explain why (decision 12).
17. **Same size and batch cap for E8.** Peak memory on a 1,000-id batch was 1,439 MB for E8 against
    1,442 MB for E7, measured the same way, and the feature pack is 18.6 MB for both. So 1 vCPU /
    2 GiB with `MAX_BATCH=1000` stays.
18. **Keep `e7_v1` on Docker Hub as the rollback.** Going back is one change in Azure, the image tag,
    with no rebuild. The E7 scores and contact-list files stay in `outputs/` for the same reason.

### Added for the model's inputs and outputs, service 1.1.0 (25 Dec)

Measured on the real server (uvicorn, real HTTP requests) held to one CPU, outside Azure. It idles at
about 1,000 MB there, against about 942 MB in the container; the limit is 2,048 MB.

19. **One request scores at a time, 256 customers per batch.** The 1,000-id cap protects against one
    big request, not two at once, and nothing stopped two. On the code behind `e8_v1`, two `/scores`
    requests of 1,000 copies of the longest-history customer (5669, 694 events) peaked at
    **2,342 MB**, over the limit. Three changes, each measured:

    | Two requests at once | Peak |
    |---|---|
    | `e8_v1` as live, 1,000 copies of 5669 | 2,342 MB |
    | `e8_v1` as live, 1,000 different customers with 128+ events | 2,253 MB |
    | Events encoded once per customer (PR #24): copies / different customers | 1,037 / 2,251 MB |
    | The same with a lock only, different customers | about 1,900 MB |
    | The same with `batch_size=256` only, different customers | 1,449 MB |
    | **1.1.0, lock and 256: copies / different customers** | **1,020 / 1,214 MB** |

    The highest peak seen on 1.1.0 was 1,227 MB, with four such requests at once. The lock alone
    would have left about 150 MB. The batch size does not change the scores: over all 80,000
    customers the largest difference from `outputs/scores_e8_v1.csv` is 2.1e-7 (mean 2.0e-9) with
    identical ranks, and own-fold parity is unchanged at 1.74e-4.

    One sighting on Azure, not proof: on 27 Dec, two 1,000-customer requests to the old `e8_v1` were
    followed by an uptime of 14.4 s where 20.4 s had been read before them, and `/health` stalled for
    10.3 s. A container killed for memory would look like that, but Azure was switching revisions in
    the same two minutes and Express keeps no logs, so the cause cannot be settled. The same check on
    1.1.0 showed no restart.
20. **Wait at most 30 seconds, and never in a worker thread.** A request that has waited 30 s gets a
    503 that says the service is busy and to retry. A full batch of long histories took 14 s, so
    the fourth in a row gets the 503. The wait is on the event loop because there are only 40 worker
    threads: with 60 requests waiting inside them, every endpoint that needs a thread would hang.
    `/health` and `/docs` answered within 0.2 s throughout. Tested in `test_service.py`, and the
    tests fail if the lock is removed or moved into the threads.
21. **Official tiers travel as their own file, pinned by hash.** Offer eligibility needs
    `customers.customer_tier`; the feature pack's tier is recomputed from spend and is higher for 61
    customers. `customer_tier.csv` is an asset on Release `egus-e8-v1`, written by
    `build_customer_tiers.py`, and the service refuses to start on any other file. Its sha256 is in
    `app/pack.py`, not in the pack's manifest, because changing the released pack would break the
    `e8_v1` build.
22. **`/uplift` serves a labelled dummy, built at startup.** The W3 model does not exist yet and the
    optimiser needs something to build against. Every row says `is_dummy` 1 and `uplift_dummy_v0`.
    Building it takes about 0.4 s, so no 9 MB file is stored anywhere.
23. **`service_version` next to `model_version`.** The endpoints changed and the model did not, so
    `model_version` stays `e8_v1` and scores cached from `e8_v1` stay valid.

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

Since 23 Dec the container runs `egysl/shopsphere-predict:e8_v1`, digest
`sha256:6869547eb17ea3eb2c33a4a55d297a854c78278d9bb2157e21b2df5ef25e3579`, built from
`REPO_SHA=47f0535` and switched to by the steps in §5. Every other setting in the table is
unchanged; the image itself now sets `MAX_BATCH=1000` as well.

Since 27 Dec it runs `egysl/shopsphere-predict:e8_v1-limbs1`, digest
`sha256:cad72227f0037cae3f7710b05267be527b8cd8d2ab03159c2eb12b09f854216e`, built from
`REPO_SHA=a1426dd`, with every other setting unchanged. **Rollback:** Containers → Edit and deploy →
change the tag back to `e8_v1` → save. `/health` then shows no `service_version`, and `/whatif`,
`/features` and `/uplift` return 404, so tell the AI pair. `check_service.py` fails on `e8_v1` by design.

## 5. Redeploying a new model version

1. Follow [`README.md` → After a retrain](README.md#after-a-retrain), steps 1–4: publish the new
   bundle, rebuild the feature pack, regenerate `outputs/scores_<version>.csv`, then build, test
   locally at `http://localhost:7860/health`, tag `egysl/shopsphere-predict:<version>` and push.
2. Record the digest of the pushed image:
   `docker inspect --format "{{index .RepoDigests 0}}" egysl/shopsphere-predict:<version>`
3. Azure portal → Container Apps → `shopsphere-predict` → **Containers** → edit the container: change
   the image tag and, unless the Dockerfile sets it, `MODEL_VERSION`. Saving creates a new revision.
   Some Express settings are in the separate interface at containerapps.azure.com.
4. Run the checklist in §6 against the live URL, with `check_service.py`. The expected scores and ranks change with the
   model, so take them from the new scores file.
5. Record the version, digest and results in `README.md` and in §2 here, then tell the AI pair
   the version changed. Every response carries `model_version`, so cached scores can be
   spotted.
6. Re-measure memory on a 1,000-id batch if the feature pack grew. The limit is 2 GiB.

Two things learned on the E8 redeploy:

- **Zip each release folder from its parent**, so `e8_v1.zip` unpacks to `e8_v1/` and
  `feature_pack.zip` to `feature_pack/`. `shutil.make_archive(..., root_dir=<the folder>)` makes a
  flat zip; the build now stops on one (decision 16).
- **Give `docker build` the real commit, never a placeholder.** In Windows Command Prompt `<` and
  `>` are redirection, so a pasted `<commit>` breaks the command before Docker sees it.

Before a live demo, set min replicas to 1 an hour beforehand and back to 0 afterwards. A two-hour
demo uses two of the roughly 50 free hours.

## 6. Verification checklist

Run after every deploy. Expected values are for `e8_v1`, from `outputs/scores_e8_v1.csv` and
`outputs/contact_list_e8_v1_k6709_age.csv`. From the repo root:

```
python deploy/check_service.py https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io
```

It runs both tables below, prints PASS or FAIL for each check and ends with exit code 1 if any fails.
The same command with `http://127.0.0.1:7860` checks an image locally before it is pushed. The 23 Dec
column was done by hand from a browser.

| Check | Expected | 23 Dec result |
|---|---|---|
| `GET /health` | status ok, `models_loaded` 25, `customers` 80000, current `model_version` | ok, 25, 80000, `e8_v1`, no-history 6455; startup 0.9 s; first call 6.3 s from zero replicas |
| `GET /score/33281` (top customer) | score 0.99441, rank 1 (0.994411 in a batch — see the notes) | 0.99441, rank 1 |
| `GET /score/16` (no history) | scored, not 404: 0.038468, rank 47252 | 0.038468, rank 47252 |
| `GET /score/999999` / `GET /score/abc` | 404 / 422 | 404 / 422 |
| `POST /scores`, 1,001 ids | 413 — proves `MAX_BATCH=1000` is live (the code default is 5,000) | 413 "batch of 1001 exceeds the limit of 1000" |
| `POST /scores`, exactly 1,000 ids | 200, and `/health` uptime still rising afterwards (no out-of-memory restart) | 200 in 10.0 s; uptime 51.8 → 62.1 s, startup unchanged |
| `POST /scores`, known ids + one unknown | known ids scored, unknown in `not_found` | [33281, 16, 1] scored, `not_found` [999999] |
| `GET /contact-list?k=6709&fair=age`, alpha 0 then 1 | 6,709 rows; age shares shift (<25 ≈ 20.0% → 16.3%, 55+ ≈ 5.9% → 8.4%); `unknown` group present; alpha 1 identical to the contact-list file | 20.0% → 16.3%, 5.9% → 8.4%, unknown 5.4%; alpha 0 equals `fair=none`; alpha 1 is the file's 6,709 customers in the file's order; 497 customers differ between alpha 0 and 1 |
| `GET /contact-list?k=10&fair=bogus` | 422 | 422 |
| `GET /reasons/33281` | 501 | 501 |
| `GET /` | redirects to `/docs` | redirects |
| Live scores vs the scores file, 1,000 customers (every 80th id) | max difference < 1e-5 | max 5.0e-7, mean 2.5e-7 — the API rounds to 6 decimals |

**From service 1.1.0** (image `e8_v1-limbs1`), as well as everything above, except that `/reasons`
now names the AI pair in its message:

| Check | Expected | 27 Dec result, live |
|---|---|---|
| `GET /health` | `service_version` 1.1.0, `model_version` still `e8_v1` | 1.1.0, `e8_v1`, 25 models; startup 2.9 s. First call from zero replicas, timed on 28 Dec: 11.5 s |
| `POST /whatif`, customer 33281, changes `[{}, {"loyalty_score": 0.5}]` | baseline 0.994411, second score 0.993565, `real_scenario` true | 0.994411, 0.993565 |
| `POST /whatif`, customer 16, change `{"age": -5}` | 422, "outside 18 to 78" | 422, "outside 18 to 78" |
| `POST /whatif`, customer 900001 / 201 variants | 404 / 413 | 404 / 413 |
| `GET /features` | 51 features | 51 |
| `GET /features/33281` / `GET /features/900001` | 51 values, `customer_tier` Platinum, `total_orders` 85 / 404 | 51 values, 85 / 404 |
| `GET /uplift/3098` | Bronze, 7 offers, all `is_dummy` 1, `OFF-V15` not eligible (the pack's tier would allow it) | Bronze, 7 offers, all dummies, `OFF-V15` not eligible |
| Two `POST /scores` of 1,000 ids at once, `/health` meanwhile | both 200, `/health` answers at once, uptime still rising afterwards (no restart) | both 200 in 8.6 s; slowest `/health` 0.16 s; uptime 207.3 → 216.0 s |

The first table's checks passed again on 27 Dec, 21 of 21 in all: `/score/33281` 0.99441, rank 1;
`/score/16` 0.038468, rank 47252; contact list identical to the file, 497 customers swapped; 1,000
customers in 7.7 s, **max difference 5.6e-7**. That is slightly above the 5.0e-7 of 23 Dec because
batches of 256 move a score by up to 2.1e-7 before the API rounds it (decision 19). The local run
before the push also passed 21 of 21, in a container limited to 2 GiB.

Three notes on the evidence:

- **The score difference is the parity evidence; rank agreement is not.** `/score` reads `rank` from
  the same table it would be compared with, so a rank check against that file cannot fail.
- **A customer scored alone can differ from the file in the seventh decimal.** One customer runs
  through the network with different tensor shapes from a batch, and float32 arithmetic rounds
  differently: customer 33281 scores 0.99441046 alone and 0.99441063 in any batch (reproduced
  outside Azure with the same bundle and pack). Rounded to 6 decimals that is 0.994410 against
  0.994411. So compare batches with the file, and expect 0.99441 from `/score/33281`.
- **Never compute precision@k from the scores file.** It averages all 25 models, and 20 of them saw
  each of the 64,000 training customers. The honest figures are the out-of-fold ones in
  `models/egus/results/` (`compare_5fold_e8.csv`, and `metrics.json` for the team holdout).

The same checks passed for `e7_v1` on 5 Dec: startup 0.8 s; `/score/33281` 0.995062, rank 1;
`/score/16` 0.037538, rank 47613; 1,000 ids in 9.1 s with no restart; age shares
20.15% → 16.31% (<25) and 5.83% → 8.38% (55+); parity max 5.0e-7. A spot check on 22 Dec found
`e7_v1` still healthy (6.4 s from a cold start).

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
| E8's `e8_v1.zip` on the release unpacked flat | The Kaggle notebook zipped from inside the folder (`shutil.make_archive(..., root_dir=e8_v1)`); the Dockerfile expects an `e8_v1/` top folder, as `e7_v1.zip` has | Re-zipped with the folder, every file checked identical, and replaced on the release. The build now stops on a flat zip (decision 16) |
| `docker build` failed at once on Windows | The command was pasted with a `<…>` placeholder still in it, which Command Prompt reads as redirection | Rerun with the real commit, `REPO_SHA=47f0535` (§5) |
| `InconsistentVersionWarning` from scikit-learn at startup (E8) | E8's preprocessors were pickled under scikit-learn 1.6.1 on Kaggle; the image pins 1.9.1 | Checked rather than changed: all 80,000 customers rescored under 1.9.1 against Kaggle's scores, max difference 2.98e-8, mean 1.97e-9, rank order identical. The warning is expected and harmless for this bundle |
| `/score/33281` gave 0.99441 where the scores file says 0.99441063 | Scoring one customer alone runs different tensor shapes from a batch, so float32 rounding differs by about 2e-7 | Not a fault. Reproduced outside Azure; §6 now expects 0.99441 from `/score` and checks parity on batches |

## 8. What we would not trust in production

- **The score table is a second copy of the model's output.** If someone redeploys with a stale
  scores file, ranks and contact lists go wrong while live scores stay right. A test catches it, but
  only if it is run. Better: compute the table on first boot and cache it.
- **No log history.** If the service failed overnight there would be no record of why.
- **No authentication or rate limiting.** One caller sending large requests back to back keeps the
  scoring lock busy, and everyone else gets 503s. Acceptable for a public demo with pseudonymous ids; not
  for real customer data.
- **One replica and a cold start.** The first request after idle took 11.5 s on 1.1.0, against 6.3 s on
  `e8_v1`: one measurement of each, 1.1.0 timed on `/docs` in a browser on 28 Dec and `e8_v1` on
  `/health` on 23 Dec. `/health` then reported 2.9 s of startup (0.9 s on `e8_v1`), so part of the
  increase is the service's own. There is no second replica if the first fails. For a demo, set min
  replicas to 1 (§5).
- **Manual deploys.** `check_service.py` only protects a deploy if someone runs it.
- **The feature pack only works for a frozen snapshot.** New customers or new events would need the
  inputs computed at request time.
- **The registry token can expire.** If it does, the next image pull fails. Check its expiry on Docker
  Hub before the Final.
- **Pickled preprocessors tie a bundle to a scikit-learn version.** E8 was checked under 1.9.1
  (§7); a bundle trained under another version needs the same rescoring check, because a version
  mismatch is the one thing here that can change a score without an error.

## 9. Still open

- The feature roles (which features staff can change) are provisional until agreed with the AI pair.
- The W3 uplift model: until it exists `/uplift` serves random numbers, marked as a dummy.
- **`/reasons` is a proposal, not a decision:** that the AI pair's explanations supply the reasons and
  this service does not. To be settled with them; changing or removing the path is a team decision
  (spec §7), and if they disagree the 501 message needs a new image.
- Confirm the agents read `outputs/scores_e8_v1.csv` and store `model_version` `e8_v1`
  (§5 step 5).

Done on 23 Dec: the E8 redeploy (A4 fix, retrain, `e8_v1` live), and the Hugging Face leftovers in
`app/main.py` and `test_service.py` (PR #22).
