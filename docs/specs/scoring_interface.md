# Scoring interface — contract for the agents

Owner: Egus (team base model). Status: **draft for team agreement**, written Week 6; updated
23 Dec 2026 (Week 10) for E8.
Model: E8, GRU with attention pooling + MLP, 25 models (5 folds × 5 seeds), bundle `e8_v1`. E8 is
E7 retrained on corrected session durations (audit A4); E7 (`e7_v1`) was served until 23 Dec.

This is the one way the agents get purchase scores. Agreeing it now means the three agents can be
built against a stable shape while the model underneath keeps changing — it has changed once
(E7 → E8) and may change again before the Week 13 freeze.

**Rule that makes that safe: never cache a bare score.** Every response carries `model_version`.
Store it next to anything you keep, and treat a change in it as "my cached numbers are stale".

---

## 1. Two transports, one contract

| | Use | Always available? |
|---|---|---|
| **File** — `outputs/scores_<model_version>.csv` | Default. Batch work, notebooks, anything offline | Yes, it is in the repo |
| **HTTP** — the deployed service | Live demo, single lookups, the dashboard | While the Azure service is up. It scales to zero when idle, so the first call after a few quiet minutes is slower |

Build against the **file** first. The HTTP service is for the demo and for anything interactive;
it must never be the only path, or a dead network at PR2 kills the whole app.

Both return identical numbers for the same `model_version`.

### File schema

`outputs/scores_<model_version>.csv`

| Column | Type | Notes |
|---|---|---|
| `customer_id` | integer | All 80,000 customers. IDs are plain integers (0-79,999), not codes |
| `score` | float 0–1 | Calibrated probability of a purchase 1–30 Oct 2024 |
| `rank` | int | 1 = highest score |

The model version is in the file name, not in a column. (Earlier drafts of this spec listed a
`model_version` column; the published file has never had one.)

A companion `outputs/contact_list_<model_version>_k<k>_<fair>.csv` holds a pre-built weekly list
with the fairness allocation already applied, for anyone who does not want to redo it.

---

## 2. HTTP endpoints

Base URL: `https://shopsphere-predict.blackground-5715efed.malaysiawest.azurecontainerapps.io`
(interactive docs at `/docs`). Hosting details: [`deploy/README.md`](../../deploy/README.md).

### `GET /health`
```json
{ "status": "ok", "model_version": "e8_v1", "models_loaded": 25, "customers": 80000,
  "snapshot": "2024-09-30", "no_history_customers": 6455,
  "startup_seconds": 0.9, "uptime_seconds": 1.6 }
```

### `GET /score/{customer_id}`
```json
{ "customer_id": 33281, "score": 0.99441, "rank": 1, "model_version": "e8_v1" }
```
A customer scored alone can differ from the same customer in a batch, or in the scores file, in
the seventh decimal (float32 rounding): 33281 is 0.99441 here and 0.994411 in `/scores` and the
file. The rank is the same either way.
Unknown id → `404`. **A customer with no history is not an error** — 6,455 customers (8%) have no
sessions and no orders at the cutoff, and the model scores them through a learned start token.
Expect a low score, not a 404.

### `POST /scores`
```json
{ "customer_ids": [33281, 1, 999999] }
```
```json
{ "model_version": "e8_v1",
  "scores": [ {"customer_id": 33281, "score": 0.994411, "rank": 1},
              {"customer_id": 1, "score": 0.000004, "rank": 77596} ],
  "not_found": [999999] }
```
Batch size is capped at 1,000; over that returns 413. The cap is what keeps the 2 GiB container
safe (peak memory 1,424 MB at 1,000 ids, 2,472 MB at 5,000). Split bigger jobs, or read the file.
Unknown ids come back in `not_found` rather than failing the whole request.

### `GET /contact-list`

| Parameter | Default | Meaning |
|---|---|---|
| `k` | required | List size. See §4 |
| `fair` | `none` | `none`, `age`, `tier` or `region` — the grouping for equal-opportunity allocation |
| `alpha` | `1.0` | `0` = plain top-k by score, `1` = equal expected recall across groups |

```json
{ "model_version": "e8_v1", "k": 6709, "fair": "age", "alpha": 1.0,
  "customers": [ {"customer_id": 33281, "score": 0.994411, "rank": 1, "group": "35-44"} ] }
```

### `GET /reasons/{customer_id}`
Not in v1. Arrives Week 12. Returns the per-customer selection reason the Compliance agent needs
for the W9 audit log — `retention_offer_policy.md` §7 requires that automated lists *"record, for
each customer, the reason they were selected and the offer chosen"*. Until then it returns **501
Not Implemented**, not 404: the endpoint is planned, not missing. Build the surface against it and
leave the content empty.

---

## 3. What the fairness option actually does

Ranking purely by probability fills the list with the groups that buy most. Measured on E8
(5-fold out-of-fold scores, 64,000 customers): in a list of 6,709, recall is 51.5% for under-25s and
33.2% for over-55s — an 18.3 point gap. With `fair=age&alpha=1.0` that becomes 2.1 points, at a cost
of 0.005 list precision (0.6081 → 0.6028: 36 fewer buyers found out of about 4,080). E7 measured
18.1 → 2.3 points, 32 fewer out of 4,076 (`models/egus/results/bias_e8.csv`, `bias_e7.csv`).

Two things to understand before using it:

- **It is applied when the list is picked, not inside the model.** Scores stay honest calibrated
  probabilities in every group. Nothing about `/score` changes when you use `fair`.
- **`alpha` is a business dial, not a tuning knob.** 0 keeps the plain ranking, 1 equalises
  expected recall. The Targeting agent should expose the choice rather than hard-code 1.0.

By loyalty tier the disparity is much larger — Bronze customers are 24% of October buyers and 3%
of a plain top-6,709 list — but it comes from base rates (Bronze buys at 5.4%, Platinum at 52.7%),
and LightGBM shows the same pattern. `fair=tier` is available, but whether to use it is a business
question about the retention budget, not a model fix.

---

## 4. Choosing k

k comes from the weekly retention budget and the offer mix, not from the model. From
`claude/lightgbm_baseline_result.md`, one week's $29,500 buys:

| Offer | Cost per offer | k | P@k (out-of-fold, E8) |
|---|---|---|---|
| OFF-SRC | $10.00 | 2,950 | 0.760 |
| OFF-V20 | $4.39 | 6,709 | 0.608 |
| OFF-V10 | $0.76 | 38,941 | — |

6,709 is the working default. **The team has not fixed the headline k**; until it does, the
Targeting agent should take k as a parameter rather than baking one in. At the cheapest offer the
budget stops binding at all and the real limits become the 2-messages-per-week cap and the 30-day
contact rule (`retention_offer_policy.md` §6).

---

## 5. One thing you must not do with these scores

**Do not compute precision@k, AUC or PR-AUC over the full scores file and report it as a result.**

The bundle averages 25 models. For the 64,000 training customers, 20 of those models saw that
customer during training, so their scores are optimistically biased. Only the 16,000 test
customers are clean. Mean predicted score over all 80,000 is 0.1476 (E7: 0.1492) against a base
rate of 0.1457, which is close enough that the bias is easy to miss.

The honest evaluation numbers are the out-of-fold ones. Over the 64,000 training customers
(`models/egus/results/compare_5fold_e8.csv`): ROC-AUC 0.8752, PR-AUC 0.5803, P@1000 0.887,
P@6709 0.608. On the team's 12,800-customer holdout (`models/egus/results/metrics.json`): ROC-AUC
0.8772, PR-AUC 0.5790.

A contact list built from the scores file is fine as a demonstration. Its apparent precision is not
an evaluation result.

---

## 6. What each agent needs

Roles below; owners to be confirmed by the team.

**Targeting (W2, W3)** — `/contact-list` with `k`, `fair` and `alpha` exposed to the user, plus
`/score` for single lookups. W3's expected-value calculation may treat `score` as a probability:
it is calibrated (5-fold ECE 0.0033). Out of fold, with the 5 seeds averaged as the deployed model
does, the top decile predicts 0.616 against an actual 0.616, and a plain top-6,709 list predicts
0.607 against an actual 0.608, so an expected-buyer count from these scores is close to unbiased.
(Earlier versions of this spec said the top decile ran 1–2 points high, 0.64 against 0.61; that was
one E7 seed on its own. E7 with 5 seeds was 0.624 against 0.618.) W2's explanations
need `/reasons`, which is Week 12 — until then, build the surface and leave the content empty.

**Compliance (W4, W9)** — the scores file plus `/reasons` later. Compliance checks run on the
database (consent flags, open tickets, the 30-day contact rule), not on this service; what you
need from here is the score, the rank and the `model_version` to write into the audit log. At the
cutoff there are 1,634 `do_not_contact`, 25,586 email opt-outs, 52,383 SMS opt-outs, 42 open
High-priority tickets and 2,910 customers contacted in September.

**Analytics (W6)** — the scores file. For anything aggregate, read the file rather than looping
over `/score`; the service is not built for 80,000 single calls. Breakdowns by age band and region
tier (actual rate, mean prediction, recall with and without the age-fair list) already exist in
`models/egus/results/bias_e8.csv` (`bias_e7.csv` for E7). §5 applies with particular force here.

---

## 7. Versioning

`model_version` changes when the model is retrained. So far: `e7_v1` until 23 Dec 2026, `e8_v1`
since (the A4 duration fix); possibly a third at the Week 13 freeze. Each bump republishes the
scores file under a new name; the old file stays in `outputs/` so nothing breaks mid-build —
`outputs/scores_e7_v1.csv` and `outputs/contact_list_e7_v1_k6709_age.csv` are still there.

What will **not** change without a team discussion: the column names in the scores file, the
endpoint paths, and the meaning of `score`.

---

## 8. Open questions for the team

1. Owners for the three agents.
2. The headline k (§4).
3. Should `/contact-list` apply compliance filters, or return the ranked list and leave filtering
   to the Compliance agent? Proposed: **leave it out** — this service's job is scores, and mixing
   consent rules into it makes both harder to test.
4. ~~Batch cap on `/scores`.~~ Settled at **1,000** (5 Dec), set by the memory of the Azure
   container. See §2.
