# Scoring interface — contract for the agents

Owner: Egus (team base model). Status: **draft for team agreement**, written Week 6; updated
23 Dec 2026 (Week 10) for E8 and 28 Dec for service 1.1.0, live since 27 Dec.
Model: E8, GRU with attention pooling + MLP, 25 models (5 folds × 5 seeds), bundle `e8_v1`. E8 is
E7 retrained on corrected session durations (audit A4); E7 (`e7_v1`) was served until 23 Dec.

This is the one way the agents get purchase scores. Agreeing it now means the agents can be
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
{ "status": "ok", "model_version": "e8_v1", "service_version": "1.1.0",
  "models_loaded": 25, "customers": 80000,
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
Batch size is capped at 1,000; over that returns 413. The cap alone does not keep the 2 GiB
container safe: two such requests at once used to need 2,342 MB. From 1.1.0 the service also scores
one request at a time, in batches of 256 customers, and the highest peak measured is 1,227 MB
(`deploy/DEPLOYMENT.md` decision 19). Split bigger jobs and send them one after another, or read
the file.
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

### `POST /whatif`, `GET /features`, `GET /features/{customer_id}`, `GET /uplift/{customer_id}`
**From `service_version` 1.1.0, live since 27 Dec 2026.** If `/health` shows no `service_version`, the
service has been rolled back to `e8_v1` and these return 404; use the Python versions in §9 and §10
meanwhile.

`POST /whatif` scores one customer with some profile values changed: at most **200 variants** per
request (the Python function takes 1,000; run SHAP there, not here). Same rules and same result as §9.
`null` means blank; `mode` is `scenario` (default) or `explain`.
```json
{ "customer_id": 33281, "changes": [ {"loyalty_score": 0.5} ] }
```
```json
{ "model_version": "e8_v1", "snapshot": "2024-09-30", "customer_id": 33281, "mode": "scenario",
  "real_scenario": true, "events": "unchanged", "baseline_score": 0.994411,
  "variants": [ {"changes": {"loyalty_score": 0.5}, "score": 0.993565, "difference": -0.000846} ],
  "warnings": [] }
```
Unknown customer → 404. A value or combination that is refused → 422, with the variant and the reason
in `detail`. More than 200 variants → 413.

`GET /features` returns the feature contract as JSON: the 51 features, their types and ranges.

`GET /features/{customer_id}` returns that customer's current value of all 51, under the contract's
names: where a slider or DiCE starts. In Python: `w.values(33281)`. (Example cut to three features.)
```json
{ "customer_id": 33281, "model_version": "e8_v1", "snapshot": "2024-09-30",
  "features": { "age": 39, "loyalty_score": 0.937, "customer_tier": "Platinum" } }
```
`null` means blank. Values are not rounded, so any of them can go straight back into `/whatif`.
`customer_tier` here is the model's own, recomputed from spend; for offers use the official tier in
`/uplift/{customer_id}` (they differ for 61 customers). Unknown customer → 404.

`GET /uplift/{customer_id}` returns the customer's official tier and seven rows, one per offer, with
the columns in §10. Blank estimates are `null`. **Today these are random numbers:** `is_dummy` is 1 and
`model_version` is `uplift_dummy_v0`.

### Busy: 503
`/score`, `/scores` and `/whatif` run the model one request at a time (from 1.1.0). A request that has
waited 30 seconds gets a **503** saying the service is busy: wait about 10 seconds (`Retry-After`) and
send it again. The other endpoints never wait. So do not send scoring requests in parallel; it
is not faster.

### `GET /reasons/{customer_id}`
Returns **501**. **Proposed, not yet agreed with the AI pair:** they build the W2 explanations (SHAP, DiCE
and the LLM text) using `/whatif` or §9, so the reasons would come from their component and this
endpoint would not serve them. That includes the selection reason `retention_offer_policy.md` §7
requires for the audit log. Until it is agreed the path stays and returns 501; removing it is a team
decision (§7).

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
  expected recall. The re-engagement list (W3) should expose the choice rather than hard-code 1.0.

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
re-engagement list (W3) should take k as a parameter rather than baking one in. At the cheapest
offer the budget stops binding at all and the real limits become the 2-messages-per-week cap and the 30-day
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

## 6. Who builds what, and what they need from here

| Pair | Who | Builds |
|---|---|---|
| Deep learning | Egus | W1 purchase model (E8, this service); W3 uplift model (not built yet, §10) |
| Deep learning | Mahdiya | W4 ticket text classifier; W6 forecaster and anomaly detection. Her models have their own interface |
| AI | Pravin and Xin Ying | W2 SHAP, DiCE and LLM explanations; W3 budget optimiser and the agent that picks offer and channel; W4 policy rules, RAG and adversarial tests; W6 weekly summary and dashboard; W9 approval agent and audit log |

**Explanations (W2)** — `/whatif`, `/features` and `/features/{customer_id}` for single what-ifs and the
demo; the Python function in §9 for SHAP and DiCE, which need far more rows. The explanations
themselves are the AI pair's to build. Whether `/reasons` serves them is still a proposal (§2).

**Re-engagement list (W3)** — `/uplift/{customer_id}` or the table in §10 (a dummy today);
`/contact-list` with `k`, `fair` and `alpha` exposed to the user; and `/score` for single lookups. W3's expected-value calculation may treat `score` as a probability:
it is calibrated (5-fold ECE 0.0033). Out of fold, with the 5 seeds averaged as the deployed model
does, the top decile predicts 0.616 against an actual 0.616, and a plain top-6,709 list predicts
0.607 against an actual 0.608, so an expected-buyer count from these scores is close to unbiased.
(Earlier versions of this spec said the top decile ran 1–2 points high, 0.64 against 0.61; that was
one E7 seed on its own. E7 with 5 seeds was 0.624 against 0.618.)

**Policy checks and audit (W4, W9)** — the scores file. Policy checks run on the
database (consent flags, open tickets, the 30-day contact rule), not on this service; what you
need from here is the score, the rank and the `model_version` to write into the audit log. The reason
each customer was selected would come from the W2 explanations (proposed, §2: `/reasons`). At the
cutoff there are 1,634 `do_not_contact`, 25,586 email opt-outs, 52,383 SMS opt-outs, 42 open
High-priority tickets and 2,910 customers contacted in September.

**Dashboard (W6)** — the scores file. For anything aggregate, read the file rather than looping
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

1. ~~Owners for the agents.~~ Settled (§6).
2. The headline k (§4).
3. Should `/contact-list` apply compliance filters, or return the ranked list and leave filtering
   to the policy checks (W4)? Proposed: **leave it out** — this service's job is scores, and mixing
   consent rules into it makes both harder to test.
4. ~~Batch cap on `/scores`.~~ Settled at **1,000** (5 Dec), set by the memory of the Azure
   container; one request at a time since 1.1.0. See §2.

---

## 9. What-if scoring (for SHAP and DiCE)

Added 24 Dec 2026. In Python on your own machine; `POST /whatif` (§2) is the HTTP version. Unpack
`e8_v1.zip` and `feature_pack.zip` from Release `egus-e8-v1` and install `deploy/requirements.txt`.
No database is needed. From the repo root, with `models/egus/src` and `deploy` on `PYTHONPATH`:

```python
from app.pack import load
from shopsphere_dl.whatif import WhatIf

rows, store, _ = load("feature_pack")
w = WhatIf("e8_v1", rows, store)
w.score(33281, [{"loyalty_score": 0.5}, {"email_opt_in": 0}])      # up to 1,000 variants of one customer
```

**What the number means:** the model's probability of a purchase between 1 and 30 Oct 2024 if this
customer's record on 30 Sep 2024 had read this way. It shows how the model reacts, not what would
happen if the business made the change.

| Returned | Meaning |
|---|---|
| `baseline_score` | The customer unchanged: the same number as `/score` |
| `variants[].score`, `.difference` | Score with the changes, and the change from the baseline |
| `mode`, `real_scenario` | See below |
| `events` | Always `unchanged`: the customer's sessions and orders stay as they really were |
| `warnings` | Set when a changed feature summarises those events (see below) |
| `model_version`, `snapshot` | `e8_v1`, `2024-09-30` |

**Which features, types and ranges:** [`feature_contract_e8_v1.md`](feature_contract_e8_v1.md), and
the same as JSON in `models/egus/src/shopsphere_dl/feature_contract_e8_v1.json`. Both are generated
from the model and the feature pack. Who may change each feature is still to be agreed.

**Two modes.** `scenario` (the default) also checks combinations, so the changed row must be one a
customer could have: changing `total_orders` alone is refused, because spend, deliveries and the
order ratios no longer fit. `explain` checks single values only, because SHAP mixes values from
different customers; its results say `real_scenario: false` and must not be shown as scenarios.

**Refused, with the reason:** ids that are not real customers; values outside the range seen over the
80,000 customers; unknown categories; blanks where no customer has one; any change to `customer_id`,
`cutoff` or `snapshot_month`. Nothing is clipped or guessed.

**Changing order or visit features shows only part of the effect.** 24 of the 51 features summarise
the same sessions and orders the GRU reads one by one, and what-if scoring does not change those. On
300 lapsed customers given one new visit, the mean score went from 0.015 to 0.093 with the features
changed alone, and to 0.119 with the event added too.

**SHAP:**

```python
import shap
background = w.matrix(rows.customer_id.sample(20, random_state=0))     # 51 numeric columns
explainer = shap.KernelExplainer(w.predict_fn(33281), background.to_numpy())
values = explainer.shap_values(w.matrix([33281]).to_numpy())
```

Categories become their position in the contract's list. Measured with shap 0.54.1 on one CPU
thread: 27 seconds per customer with 20 background customers, 137 seconds with 100. SHAP here
explains the 51 profile features given the customer's own events; it does not explain the events.

---

## 10. Uplift per customer and offer (W3)

Added 24 Dec 2026. **The uplift model does not exist yet. What you can use today is a dummy: random
numbers in the agreed shape, `model_version` = `uplift_dummy_v0`, `is_dummy` = 1 in every row.** Build
the optimiser against it; never show or report its numbers. Make it with (about 4 seconds):

```
python -m shopsphere_dl.uplift --db shopsphere.db --out uplift_dummy_v0.csv.gz
```

One row per customer and offer: 80,000 x 7 = 560,000 rows. A 105-row sample is in
`models/egus/tests/uplift_dummy_v0_sample.csv`.

| Column | Meaning |
|---|---|
| `customer_id`, `offer_code` | The key. Offers as in `offer_catalogue` |
| `tier_eligible` | 1 if `offer_catalogue.eligible_tiers` allows the customer's tier (371,166 rows) |
| `estimable` | 0 for `OFF-SRC`: it was never sent, so no model can estimate it |
| `p_buy_14d_reminder` | Probability of a purchase within 14 days after a reminder only (`OFF-NONE`) |
| `p_buy_14d_offer` | The same, after this offer |
| `uplift` | `p_buy_14d_offer` - `p_buy_14d_reminder`. Can be negative |
| `uplift_low`, `uplift_high` | Interval around `uplift`. Expect wide ones: some offers reached about 150 customers per tier |
| `is_dummy`, `model_version` | Whether the numbers are invented, and what wrote them |

Rules to build on:

- **`OFF-NONE` is the baseline and has uplift 0.** It is a reminder without an incentive, not "no
  contact". Uplift is what the offer adds to a reminder.
- **Estimates are blank, never 0, when `tier_eligible` or `estimable` is 0.** The row is still there.
- **Eligibility uses `customers.customer_tier`,** not the model's `customer_tier` feature, which is
  recomputed from spend and is higher for 61 customers.
- **`tier_eligible` is the tier rule only.** Consent, open complaints, the 30-day rule and the
  service failure `OFF-SRC` needs are policy checks, made elsewhere.
- **Do not add or multiply `uplift` and `score`.** Uplift covers the 14 days after a contact; `score`
  covers 1-30 Oct 2024.
- **Refuse a dummy in anything final:** stop if `is_dummy` is 1.

The real table will keep these columns and must pass the same check (`shopsphere_dl.uplift.validate`).
