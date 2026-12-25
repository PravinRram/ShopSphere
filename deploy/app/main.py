"""ShopSphere purchase-scoring service.

Serves the team base model (GRU with attention pooling + MLP, 25 models; which version is in
MODEL_VERSION, currently e8_v1) over the contract in `docs/specs/scoring_interface.md`.

Three design points worth knowing before reading the code:

1. The 25 models are loaded **once**, at startup, by `predict.load_models`. Loading them per
   request costs about 3 seconds, which is the entire cost of scoring one customer.
2. The service holds no database. Everything the model reads was frozen into the feature pack
   by `deploy/build_feature_pack.py`, which is correct here because the snapshot is fixed at
   30 Sep 2024 and no new customers arrive. Scoring still runs the real network on every
   request -- `predict.score` is the same function the command line and the evaluation use.

The precomputed score table is used for two things only: the global `rank` returned alongside a
live score, and `/contact-list`, which needs all 80,000 scores to allocate a list. Both agree
with live inference to about 1e-9.

3. Only one request scores at a time. Two 1,000-customer requests at once took the service past
   the 2 GiB its container has, so everything that runs the model goes through `_one_at_a_time`.
   Everything else, /health and /docs included, never waits for it.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.pack import load as load_pack
from app.pack import load_tiers
from shopsphere_dl import predict, uplift
from shopsphere_dl.fairness import allocate
from shopsphere_dl.whatif import UnknownCustomer, WhatIf, WhatIfError

BUNDLE = os.environ.get("BUNDLE_DIR", "/app/artifacts/e8_v1")
PACK = os.environ.get("PACK_DIR", "/app/artifacts/feature_pack")
SCORES = os.environ.get("SCORES_CSV", "/app/artifacts/scores.csv")
TIERS = os.environ.get("TIERS_CSV", "/app/artifacts/customer_tier.csv")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "e8_v1")
SERVICE_VERSION = "1.1.0"      # the service's own code; MODEL_VERSION says which model it serves
MAX_BATCH = int(os.environ.get("MAX_BATCH", "5000"))
MAX_K = int(os.environ.get("MAX_K", "50000"))
MAX_WHATIF = 200               # variants per public request; the Python function takes 1,000
SCORE_BATCH = 256              # customers through the GRU at a time: sets peak memory, not the scores
LOCK_WAIT = 30.0               # seconds a request waits for its turn to score before it gets a 503

# Age bands exactly as scripts/compare_e7.py cuts them, so a list from this service matches the
# fairness numbers reported for E7 and E8. Customers with no age form their own group; compare_e7 calls
# it "nan" because it casts after cutting, and we relabel it for display only -- the partition,
# and so the allocation, is identical.
AGE_BINS = [0, 24, 34, 44, 54, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55+"]
GROUPINGS = {"age": "age_band", "tier": "customer_tier", "region": "region_tier"}

S: dict = {}


def age_band(rows: pd.DataFrame) -> pd.Series:
    # `.where` on the original nulls rather than replacing the string "nan": what astype(str)
    # produces for a missing categorical differs between pandas versions, and a label that
    # silently becomes "nan" in one of them is the kind of thing nobody notices in a demo.
    band = pd.cut(rows.age, AGE_BINS, labels=AGE_LABELS).astype(str)
    return band.where(rows.age.notna(), "unknown")


def check_pack_matches_bundle(pack_meta: dict, bundle_dir: str) -> None:
    """Refuse to start on a feature pack built for a different kind of bundle.

    From E8 the bundle can be trained with the A4 duration fix, which gives each event a tenth
    number. A pack built without it (or with it, for an older bundle) would make every request
    fail; better to fail once, at startup, with the reason.
    """
    with open(os.path.join(bundle_dir, "manifest.json")) as f:
        want = bool(json.load(f)["settings"].get("duration_fix", False))
    got = bool(pack_meta.get("duration_fix", False))         # packs before E8 have no entry
    if got != want:
        raise RuntimeError(f"feature pack was built with duration_fix={got} but the bundle in "
                           f"{bundle_dir} was trained with duration_fix={want}: rebuild the pack "
                           f"from this bundle (deploy/build_feature_pack.py)")


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.time()
    rows, store, pack_meta = load_pack(PACK)                 # re-hashes every file
    check_pack_matches_bundle(pack_meta, BUNDLE)             # same inputs as the bundle was trained on
    tiers = load_tiers(TIERS, rows.customer_id)              # checked against its pinned hash
    offers = uplift.make_dummy(tiers)                        # RANDOM NUMBERS until the W3 model exists
    offers = offers.astype({"offer_code": "category", "model_version": "category"}).set_index("customer_id")
    models = predict.load_models(BUNDLE, store.vocab)        # the expensive step, done once
    what_if = WhatIf(BUNDLE, rows, store, models=models, model_version=MODEL_VERSION)
    scores = pd.read_csv(SCORES).set_index("customer_id")
    groups = pd.DataFrame({"age_band": age_band(rows).values,
                           "customer_tier": rows.customer_tier.astype(str).values,
                           "region_tier": rows.region_tier.astype(str).values},
                          index=rows.customer_id.values)
    S.update(rows=rows, store=store, models=models, scores=scores, groups=groups,
             tiers=tiers, offers=offers, what_if=what_if, lock=asyncio.Lock(),
             pack=pack_meta, started=time.time(),
             startup_seconds=round(time.time() - t0, 1))
    print(f"ready: {len(models)} models, {len(rows):,} customers, {time.time() - t0:.1f}s", flush=True)
    yield
    S.clear()


app = FastAPI(title="ShopSphere purchase scoring", version=SERVICE_VERSION, lifespan=lifespan)


class ScoreRequest(BaseModel):
    # customer_id is an integer in this dataset (0..79,999), not a code like "C000123".
    customer_ids: list[int] = Field(..., min_length=1)


def _score(ids: list[int]) -> pd.DataFrame:
    """Live inference through the real network, using the preloaded models and feature pack."""
    return predict.score(BUNDLE, None, ids, store=S["store"], rows=S["rows"],
                         models=S["models"], verbose=False, batch_size=SCORE_BATCH)


async def _one_at_a_time(fn, *args):
    """Run `fn` in a worker thread, with no other scoring running; 503 after LOCK_WAIT seconds.

    The wait is on the event loop, not in a worker thread. There are only 40 of those, so requests
    queueing inside them would block every other endpoint, /contact-list for one, as well.
    """
    try:
        await asyncio.wait_for(S["lock"].acquire(), LOCK_WAIT)
    except TimeoutError:
        raise HTTPException(503, f"the service is busy scoring other requests and this one waited "
                                 f"{LOCK_WAIT:.0f} seconds; nothing is wrong with it, please retry",
                            headers={"Retry-After": "10"}) from None
    try:
        return await run_in_threadpool(fn, *args)
    finally:
        S["lock"].release()


def _rank(cid: int) -> int | None:
    return int(S["scores"].at[cid, "rank"]) if cid in S["scores"].index else None


@app.get("/", include_in_schema=False)
async def root():
    # Opening the service's URL lands on "/". Without this, anyone opening it -- an assessor
    # included -- sees {"detail": "Not Found"} and reasonably concludes it is broken. /docs is
    # FastAPI's interactive page for every endpoint below.
    return RedirectResponse("/docs")


@app.get("/health")
async def health():                    # async: answered on the event loop, so busy threads cannot delay it
    return {"status": "ok", "model_version": MODEL_VERSION, "service_version": SERVICE_VERSION,
            "models_loaded": len(S["models"]), "customers": int(len(S["rows"])),
            "snapshot": S["pack"]["snapshot"],
            "no_history_customers": S["pack"]["n_no_history"],
            "startup_seconds": S["startup_seconds"],
            "uptime_seconds": round(time.time() - S["started"], 1)}


@app.get("/score/{customer_id}")
async def score_one(customer_id: int):
    if customer_id not in S["rows"].customer_id.values:
        raise HTTPException(404, f"unknown customer_id {customer_id!r}")
    out = await _one_at_a_time(_score, [customer_id])
    # A customer with no events is not an error: 6,455 of the 80,000 have none, and the model
    # scores them through its learned start token. Expect a low score, not a 404.
    return {"customer_id": int(customer_id), "score": round(float(out.score.iloc[0]), 6),
            "rank": _rank(customer_id), "model_version": MODEL_VERSION}


@app.post("/scores")
async def score_many(req: ScoreRequest):
    if len(req.customer_ids) > MAX_BATCH:
        raise HTTPException(413, f"batch of {len(req.customer_ids)} exceeds the limit of {MAX_BATCH}")
    known = set(S["rows"].customer_id.values)
    ids = [c for c in req.customer_ids if c in known]
    not_found = [c for c in req.customer_ids if c not in known]
    out = await _one_at_a_time(_score, ids) if ids else pd.DataFrame(columns=["customer_id", "score"])
    return {"model_version": MODEL_VERSION,
            "scores": [{"customer_id": int(r.customer_id), "score": round(float(r.score), 6),
                        "rank": _rank(r.customer_id)} for r in out.itertuples()],
            "not_found": not_found}


@app.get("/contact-list")
def contact_list(k: int = Query(..., ge=1), fair: str = "none", alpha: float = Query(1.0, ge=0, le=1)):
    if fair not in ("none", *GROUPINGS):
        raise HTTPException(422, f"fair must be one of none, {', '.join(GROUPINGS)}")
    if k > MAX_K:
        raise HTTPException(413, f"k of {k} exceeds the limit of {MAX_K}")
    s = S["scores"].score
    if fair == "none":
        chosen = s.nlargest(k).index
        groups = pd.Series("all", index=chosen)
    else:
        col = GROUPINGS[fair]
        g = S["groups"][col].reindex(s.index)
        picked = allocate(s, g, k, alpha=alpha)              # equal-opportunity post-processing
        chosen = s[picked].sort_values(ascending=False).index
        groups = g.reindex(chosen)
    return {"model_version": MODEL_VERSION, "k": k, "fair": fair, "alpha": alpha,
            "customers": [{"customer_id": int(c), "score": round(float(s[c]), 6),
                           "rank": int(S["scores"].at[c, "rank"]), "group": str(groups[c])}
                          for c in chosen]}


class WhatIfRequest(BaseModel):
    customer_id: int = Field(..., strict=True)
    # One entry per variant: {feature: new value}; null means blank. The feature contract, not this
    # model, decides what is allowed, so that the API and the Python function refuse the same things.
    changes: list[dict[str, Any]] = Field(..., min_length=1)
    mode: Literal["scenario", "explain"] = "scenario"


@app.post("/whatif")
async def whatif(req: WhatIfRequest):
    """Score one customer with some profile values changed (at most 200 variants).

    The probability of a purchase in 1-30 Oct 2024 if their record on 30 Sep 2024 had read this way.
    It shows how the model reacts, not what would happen if the business made the change.
    """
    if len(req.changes) > MAX_WHATIF:
        raise HTTPException(413, f"{len(req.changes)} variants exceed the limit of {MAX_WHATIF}; for more, "
                                 f"use shopsphere_dl.whatif.WhatIf on your own machine")
    for i, change in enumerate(req.changes):
        for name, value in change.items():
            if isinstance(value, (int, float)) and not _is_finite(value):     # JSON parsers let NaN through
                raise HTTPException(422, f"variant {i}: {name} must be a finite number; use null for blank")
    try:
        out = await _one_at_a_time(S["what_if"].score, req.customer_id, req.changes, req.mode)
    except UnknownCustomer as e:
        raise HTTPException(404, str(e)) from None
    except WhatIfError as e:
        raise HTTPException(422, str(e)) from None
    out["baseline_score"] = round(out["baseline_score"], 6)
    for v in out["variants"]:
        v["score"], v["difference"] = round(v["score"], 6), round(v["difference"], 6)
    return out


def _is_finite(x: int | float) -> bool:
    try:
        return math.isfinite(x)
    except OverflowError:                                    # an integer too large for a float
        return False


@app.get("/features")
async def features():
    """The feature contract: the 51 profile features /whatif accepts, with types and ranges."""
    return S["what_if"].contract


@app.get("/features/{customer_id}")
async def features_one(customer_id: int):
    """One customer's current values of those 51 features: where a what-if starts. null = blank."""
    try:
        values = S["what_if"].values(customer_id)
    except UnknownCustomer as e:
        raise HTTPException(404, str(e)) from None
    contract = S["what_if"].contract
    return {"customer_id": customer_id, "model_version": contract["model_version"],
            "snapshot": contract["snapshot"], "features": values}


@app.get("/uplift/{customer_id}")
async def uplift_one(customer_id: int):
    """Uplift per offer for one customer. DUMMY: random numbers until the W3 model exists."""
    if customer_id not in S["tiers"].index:
        raise HTTPException(404, f"unknown customer_id {customer_id!r}")
    rows = S["offers"].loc[[customer_id]].reset_index()
    rows = rows.astype(object).where(rows.notna(), None)     # blanks are null in JSON
    version, dummy = rows.model_version.iloc[0], int(rows.is_dummy.iloc[0])
    return {"customer_id": customer_id, "customer_tier": S["tiers"][customer_id], "model_version": version,
            "is_dummy": dummy, "baseline_offer": uplift.BASELINE,
            **({"warning": "random numbers, not estimates: never show or report them"} if dummy else {}),
            "offers": rows.to_dict("records")}


@app.get("/reasons/{customer_id}")
async def reasons(customer_id: int):
    # W2 explanations belong to the AI pair (agreed 24 Dec 2026). The path stays, and says so, because
    # endpoint paths do not change without a team discussion (spec s7).
    raise HTTPException(501, "reasons are not served here: the W2 explanations (SHAP, DiCE, LLM text) are "
                             "made by the AI pair's component, from this model through POST /whatif or "
                             "shopsphere_dl.whatif")
