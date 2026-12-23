"""Tests for the deployed scoring service.

Run with the artifacts in place:

    PYTHONPATH=models/egus/src:deploy \\
      BUNDLE_DIR=models/e8_v1 PACK_DIR=feature_pack SCORES_CSV=outputs/scores_e8_v1.csv \\
      pytest deploy/test_service.py -q

Tests that need the database skip without SHOPSPHERE_DB, so this suite still runs in the
container, where there is no database by design.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd
import pytest

BUNDLE = os.environ.get("BUNDLE_DIR")
PACK = os.environ.get("PACK_DIR")
SCORES = os.environ.get("SCORES_CSV")
DB = os.environ.get("SHOPSPHERE_DB")
HERE = os.path.dirname(os.path.abspath(__file__))
EGUS = os.path.join(HERE, os.pardir, "models", "egus")

needs_artifacts = pytest.mark.skipif(not (BUNDLE and PACK), reason="BUNDLE_DIR and PACK_DIR not set")
needs_scores = pytest.mark.skipif(not SCORES, reason="SCORES_CSV not set")
needs_db = pytest.mark.skipif(not DB, reason="SHOPSPHERE_DB not set")


@pytest.fixture(scope="module")
def pack():
    from app.pack import load
    return load(PACK)                      # verifies every file against its sha256


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:             # the context manager runs startup
        yield c


# --------------------------------------------------------------------------- parity

@needs_artifacts
def test_export_reproduces_the_recorded_out_of_fold_scores(pack):
    """The parity check that means something.

    `results/holdout_<run>.csv` (E7, E8, ...: the bundle's own run) holds OUT-OF-FOLD scores:
    each customer scored only by the fold model that never saw them. The deployed bundle averages
    all 25 models, 20 of which trained on that customer, so comparing the two gives a ~0.11
    difference that looks like a defect and is not one. The real check restricts the bundle to
    each customer's own fold.
    """
    from shopsphere_dl import predict
    rows, store, _ = pack
    with open(os.path.join(BUNDLE, "manifest.json")) as f:
        run = json.load(f)["run"]
    folds = pd.read_csv(os.path.join(EGUS, "folds.csv"))
    holdout = pd.read_csv(os.path.join(EGUS, "results", f"holdout_{run}.csv"))
    fold_col = next(c for c in folds.columns if c != "customer_id")
    merged = holdout.merge(folds, on="customer_id")
    assert len(merged) > 1000, "expected the holdout customers to carry a fold label"

    all_models = predict.load_models(BUNDLE, store.vocab)
    worst = 0.0
    for fold in sorted(merged[fold_col].dropna().unique()):
        ids = merged.loc[merged[fold_col] == fold, "customer_id"].to_numpy()[:400]
        own = [m for m in all_models if re.search(rf"_f{int(fold)}\.pt$", m["name"])]
        assert len(own) == 5, f"expected 5 seed models for fold {int(fold)}, found {len(own)}"
        got = predict.score(BUNDLE, None, ids, store=store, rows=rows, models=own, verbose=False)
        ref = merged.set_index("customer_id").loc[ids, "score_5seeds"].to_numpy()
        worst = max(worst, float(np.abs(got.score.to_numpy() - ref).max()))
    assert worst < 1e-3, f"own-fold scores drifted from the recorded out-of-fold scores: {worst:.2e}"


@needs_artifacts
def test_pack_was_built_for_this_bundle(pack):
    """The service refuses to start on a pack whose duration setting differs from the bundle's."""
    from app.main import check_pack_matches_bundle
    _, store, meta = pack
    check_pack_matches_bundle(meta, BUNDLE)                       # this pack: must pass
    with pytest.raises(RuntimeError, match="duration_fix"):
        check_pack_matches_bundle({**meta, "duration_fix": not meta.get("duration_fix", False)}, BUNDLE)
    from shopsphere_dl.sequences import numeric_columns
    assert store.numeric.shape[1] == len(numeric_columns(meta.get("duration_fix", False)))


@needs_artifacts
@needs_db
def test_pack_scores_match_scoring_straight_from_the_database(pack):
    """The pack must be a faithful freeze, not an approximation."""
    from shopsphere_dl import predict
    rows, store, _ = pack
    ids = list(rows.customer_id.iloc[::97][:300])
    from_pack = predict.score(BUNDLE, None, ids, store=store, rows=rows, verbose=False)
    from_db = predict.score(BUNDLE, DB, ids, verbose=False)
    diff = np.abs(from_pack.set_index("customer_id").score - from_db.set_index("customer_id").score).max()
    assert diff < 1e-6, f"pack and database disagree by {diff:.2e}"


# --------------------------------------------------------------------------- endpoints

@needs_artifacts
@needs_scores
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == 25
    assert body["customers"] == 80000
    assert body["snapshot"] == "2024-09-30"


@needs_artifacts
@needs_scores
def test_unknown_customer_is_404_and_bad_type_is_422(client):
    assert client.get("/score/99999999").status_code == 404
    assert client.get("/score/not-a-number").status_code == 422


@needs_artifacts
@needs_scores
def test_a_customer_with_no_history_is_scored_not_rejected(client, pack):
    """6,455 customers have no events. The model has a learned start token for exactly this."""
    rows, store, meta = pack
    no_history = sorted(set(rows.customer_id) - set(store.customer_ids))
    assert len(no_history) == meta["n_no_history"]
    r = client.get(f"/score/{no_history[0]}")
    assert r.status_code == 200, r.text
    assert 0.0 <= r.json()["score"] <= 1.0


@needs_artifacts
@needs_scores
def test_batch_reports_unknown_ids_instead_of_failing(client, pack):
    rows, _, _ = pack
    known = int(rows.customer_id.iloc[0])
    r = client.post("/scores", json={"customer_ids": [known, 99999999]})
    assert r.status_code == 200
    body = r.json()
    assert body["not_found"] == [99999999]
    assert [s["customer_id"] for s in body["scores"]] == [known]


@needs_artifacts
@needs_scores
def test_batch_over_the_cap_is_refused(client):
    r = client.post("/scores", json={"customer_ids": list(range(6000))})
    assert r.status_code == 413


@needs_artifacts
@needs_scores
def test_live_score_agrees_with_the_precomputed_table(client, pack):
    """If these drift, the rank returned next to a live score is for a different number."""
    rows, _, _ = pack
    table = pd.read_csv(SCORES).set_index("customer_id")
    for cid in rows.customer_id.iloc[::9999][:6]:
        live = client.get(f"/score/{int(cid)}").json()["score"]
        assert abs(live - float(table.at[int(cid), "score"])) < 1e-5


@needs_artifacts
@needs_scores
def test_fair_allocation_moves_the_list_toward_equal_recall(client):
    """alpha is a dial, and it has to actually turn."""
    def shares(alpha):
        cs = client.get(f"/contact-list?k=6709&fair=age&alpha={alpha}").json()["customers"]
        s = pd.Series([c["group"] for c in cs]).value_counts(normalize=True)
        return s
    plain, fair = shares(0), shares(1)
    assert len(plain) == len(fair) == 6
    assert "unknown" in fair.index, "customers with no age must stay a named group, not 'nan'"
    assert fair["55+"] > plain["55+"], "the oldest band should gain share under equal opportunity"
    assert fair["<25"] < plain["<25"], "the youngest band should lose share"


@needs_artifacts
@needs_scores
def test_contact_list_rejects_a_bad_grouping(client):
    assert client.get("/contact-list?k=10&fair=height").status_code == 422


@needs_artifacts
@needs_scores
def test_reasons_is_explicitly_not_implemented(client):
    r = client.get("/reasons/0")
    assert r.status_code == 501
    assert "Week 12" in r.json()["detail"]


@needs_artifacts
@needs_scores
def test_root_sends_visitors_to_the_api_page_not_a_404(client):
    """Opening the service's URL lands on "/". A 404 there makes a working deployment look broken."""
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200
