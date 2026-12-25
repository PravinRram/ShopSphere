"""Tests for the deployed scoring service.

Run with the artifacts in place:

    PYTHONPATH=models/egus/src:deploy \\
      BUNDLE_DIR=models/e8_v1 PACK_DIR=feature_pack SCORES_CSV=outputs/scores_e8_v1.csv \\
      TIERS_CSV=customer_tier.csv \\
      pytest deploy/test_service.py -q

Tests that need the database skip without SHOPSPHERE_DB, so this suite still runs in the
container, where there is no database by design.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

BUNDLE = os.environ.get("BUNDLE_DIR")
PACK = os.environ.get("PACK_DIR")
SCORES = os.environ.get("SCORES_CSV")
TIERS = os.environ.get("TIERS_CSV")
DB = os.environ.get("SHOPSPHERE_DB")
HERE = os.path.dirname(os.path.abspath(__file__))
EGUS = os.path.join(HERE, os.pardir, "models", "egus")

needs_artifacts = pytest.mark.skipif(not (BUNDLE and PACK), reason="BUNDLE_DIR and PACK_DIR not set")
# The service starts only with every artifact, so an endpoint test needs both files.
needs_scores = pytest.mark.skipif(not (SCORES and TIERS), reason="SCORES_CSV and TIERS_CSV not set")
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
    assert (body["model_version"], body["service_version"]) == ("e8_v1", "1.1.0")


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
    assert "AI pair" in r.json()["detail"] and "/whatif" in r.json()["detail"]


@needs_artifacts
@needs_scores
def test_root_sends_visitors_to_the_api_page_not_a_404(client):
    """Opening the service's URL lands on "/". A 404 there makes a working deployment look broken."""
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
    assert client.get("/docs").status_code == 200


# --------------------------------------------------------------------------- one request scores at a time

@pytest.fixture
def slow(client, monkeypatch):
    """Replace the two scoring functions with ones that block until released, and count overlaps."""
    from app import main
    state = {"release": threading.Event(), "started": threading.Event(), "running": 0, "most": 0, "calls": 0}
    guard = threading.Lock()

    def wrap(real):
        def f(*args):
            with guard:
                state["running"] += 1
                state["calls"] += 1
                state["most"] = max(state["most"], state["running"])
            state["started"].set()
            try:
                assert state["release"].wait(60)
                return real(*args)
            finally:
                with guard:
                    state["running"] -= 1
        return f
    monkeypatch.setattr(main, "_score", wrap(main._score))
    monkeypatch.setattr(main.S["what_if"], "score", wrap(main.S["what_if"].score))
    yield state
    state["release"].set()


@needs_artifacts
@needs_scores
def test_scoring_requests_run_one_at_a_time(client, slow):
    calls = [lambda: client.get("/score/16"), lambda: client.post("/scores", json={"customer_ids": [1, 2]}),
             lambda: client.post("/whatif", json={"customer_id": 16, "changes": [{}]})] * 3
    with ThreadPoolExecutor(9) as pool:
        futures = [pool.submit(c) for c in calls]
        assert slow["started"].wait(10)
        time.sleep(0.5)                                      # time for a second one to slip in
        assert slow["calls"] == 1
        slow["release"].set()
        assert [f.result().status_code for f in futures] == [200] * 9
    assert slow["most"] == 1 and slow["calls"] == 9


@needs_artifacts
@needs_scores
def test_a_long_wait_ends_in_503_and_the_service_recovers(client, slow, monkeypatch):
    from app import main
    assert main.LOCK_WAIT == 30
    monkeypatch.setattr(main, "LOCK_WAIT", 1.0)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(client.get, "/score/16")
        assert slow["started"].wait(10)
        for call in (lambda: client.get("/score/1"), lambda: client.post("/scores", json={"customer_ids": [1]}),
                     lambda: client.post("/whatif", json={"customer_id": 1, "changes": [{}]})):
            t = time.time()
            r = call()
            assert r.status_code == 503 and 0.9 < time.time() - t < 3
            assert "busy" in r.json()["detail"] and "retry" in r.json()["detail"] and "Retry-After" in r.headers
        slow["release"].set()
        assert first.result().status_code == 200             # the one that held the lock is unharmed
    assert client.get("/score/1").status_code == 200         # and a timed-out wait leaves the lock free


@needs_artifacts
@needs_scores
def test_a_failed_request_releases_the_lock(client, monkeypatch):
    from app import main
    real = main._score
    monkeypatch.setattr(main, "_score", lambda ids: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        client.get("/score/16")
    monkeypatch.setattr(main, "_score", real)
    monkeypatch.setattr(main, "LOCK_WAIT", 1.0)
    assert client.get("/score/16").status_code == 200


@needs_artifacts
@needs_scores
def test_a_long_queue_does_not_block_the_other_endpoints(client, slow):
    """60 waiting requests: more than the 40 worker threads the server has."""
    with ThreadPoolExecutor(60) as pool:
        waiting = [pool.submit(client.get, "/score/16") for _ in range(60)]
        assert slow["started"].wait(10)
        time.sleep(1)
        for path in ("/health", "/docs", "/openapi.json", "/features", "/features/16", "/uplift/16",
                     "/contact-list?k=10"):
            t = time.time()
            assert client.get(path).status_code == 200
            assert time.time() - t < 2, f"{path} waited for the scoring queue"
        assert slow["calls"] == 1 and not any(f.done() for f in waiting)
        slow["release"].set()
        assert {f.result().status_code for f in waiting} == {200}


# --------------------------------------------------------------------------- /whatif and /features

@needs_artifacts
@needs_scores
def test_whatif_matches_score_and_the_python_function(client):
    from app import main
    changes = [{}, {"loyalty_score": 0.5}, {"email_opt_in": 0}, {"age": None, "age_is_missing": 1}]
    r = client.post("/whatif", json={"customer_id": 33281, "changes": changes})
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["baseline_score"] - client.get("/score/33281").json()["score"]) <= 1.1e-6
    direct = main.S["what_if"].score(33281, changes)
    assert [v["score"] for v in body["variants"]] == [round(v["score"], 6) for v in direct["variants"]]
    assert [v["changes"] for v in body["variants"]] == changes
    assert (body["model_version"], body["mode"], body["real_scenario"], body["events"]) == \
        ("e8_v1", "scenario", True, "unchanged")
    assert body["variants"][0]["difference"] == 0 and body["warnings"] == []


@needs_artifacts
@needs_scores
def test_whatif_takes_200_variants_and_no_more(client):
    many = [{"loyalty_score": 0.1 + i / 1000} for i in range(201)]
    ok = client.post("/whatif", json={"customer_id": 16, "changes": many[:200]})
    assert ok.status_code == 200 and len(ok.json()["variants"]) == 200
    over = client.post("/whatif", json={"customer_id": 16, "changes": many})
    assert over.status_code == 413 and "limit of 200" in over.json()["detail"]


@needs_artifacts
@needs_scores
@pytest.mark.parametrize("body, status, message", [
    ('{"customer_id": 900001, "changes": [{}]}', 404, "not in the feature pack"),
    ('{"customer_id": 16, "changes": [{"age": -5}]}', 422, "variant 0: age=-5 is outside 18 to 78"),
    ('{"customer_id": 16, "changes": [{"customer_tier": "Diamond"}]}', 422, "not one of Bronze"),
    ('{"customer_id": 16, "changes": [{"cutoff": "2025-06-30"}]}', 422, "cutoff cannot be changed"),
    ('{"customer_id": 16, "changes": [{"total_orders": 5}]}', 422, "no real customer looks like this"),
    ('{"customer_id": 16, "changes": [{"age": NaN}]}', 422, "finite number"),
    ('{"customer_id": 16, "changes": [{"age": 1e999}]}', 422, "finite number"),
    ('{"customer_id": 16, "changes": [{"age": 1' + "0" * 400 + '}]}', 422, "finite number"),
    ('{"customer_id": 16, "changes": [{"age": [30]}]}', 422, "not a single value"),
    ('{"customer_id": 16, "changes": [{"age": {"a": 1}}]}', 422, "not a single value"),
    ('{"customer_id": 16, "changes": [{"country_code": true}]}', 422, "not one of"),
    ('{"customer_id": 16, "changes": [{"": 1}]}', 422, "unknown feature"),
    ('{"customer_id": 16, "changes": []}', 422, None),
    ('{"customer_id": 16, "changes": [5]}', 422, None),
    ('{"customer_id": "16", "changes": [{}]}', 422, None),
    ('{"customer_id": true, "changes": [{}]}', 422, None),
    ('{"customer_id": 16, "changes": [{}], "mode": "anything"}', 422, None),
    ('not json', 422, None),
])
def test_bad_whatif_requests_get_a_reason_not_a_500(client, body, status, message):
    r = client.post("/whatif", content=body, headers={"content-type": "application/json"})
    assert r.status_code == status, r.text
    if message:
        assert message in r.json()["detail"]


@needs_artifacts
@needs_scores
def test_explain_mode_is_marked_as_not_a_scenario(client):
    r = client.post("/whatif", json={"customer_id": 16, "changes": [{"total_orders": 5}], "mode": "explain"})
    assert r.status_code == 200 and r.json()["real_scenario"] is False and "total_orders" in r.json()["warnings"][0]


@needs_artifacts
@needs_scores
def test_features_returns_the_committed_contract_without_roles(client):
    from shopsphere_dl.contract import load_contract
    body = client.get("/features").json()
    assert body == load_contract("e8_v1") and len(body["features"]) == 51
    assert not any("role" in f for f in body["features"]), "the roles are not agreed yet"


@needs_artifacts
@needs_scores
def test_features_of_one_customer_are_the_values_the_model_scores(client, pack):
    rows, store, _ = pack
    contract = client.get("/features").json()["features"]
    no_history = int(np.setdiff1d(rows.customer_id, store.customer_ids)[0])
    no_age = int(rows.customer_id[rows.age.isna()].iloc[0])
    blanks = 0
    for cid in (33281, 16, 3098, no_history, no_age):
        body = client.get(f"/features/{cid}").json()
        assert (body["customer_id"], body["model_version"], body["snapshot"]) == (cid, "e8_v1", "2024-09-30")
        got = body["features"]
        assert list(got) == [f["name"] for f in contract] and len(got) == 51
        row = rows[rows.customer_id == cid].iloc[0]
        for f in contract:
            value, real = got[f["name"]], row[f["name"]]
            if value is None:
                blanks += 1
                assert pd.isna(real) and f["blank_allowed"], f["name"]
            else:
                assert value == real, f["name"]                      # exact: nothing is rounded
                assert isinstance(value, {"category": str, "integer": int, "number": (int, float)}[f["type"]])
        # Sent back as a what-if, all 51 are accepted and the score does not move.
        same = client.post("/whatif", json={"customer_id": cid, "changes": [got]})
        assert same.status_code == 200 and same.json()["variants"][0]["difference"] == 0
    assert blanks > 0, "no customer here has a blank, so blanks were not tested"
    assert client.get("/features/900001").status_code == 404
    assert client.get("/features/abc").status_code == 422


# --------------------------------------------------------------------------- /uplift

@needs_artifacts
@needs_scores
def test_uplift_rows_follow_the_contract_and_say_they_are_dummies(client):
    from shopsphere_dl import uplift as U
    ids = {0: "Bronze", 3: "Silver", 17: "Gold", 6: "Platinum"}
    want = U.make_dummy(pd.Series(ids).sort_index())
    for cid, tier in ids.items():
        body = client.get(f"/uplift/{cid}").json()
        assert body["customer_tier"] == tier and body["is_dummy"] == 1 and "random numbers" in body["warning"]
        assert body["model_version"] == "uplift_dummy_v0"
        got = pd.DataFrame(body["offers"])
        assert (got.is_dummy == 1).all() and (got.model_version == "uplift_dummy_v0").all()
        assert list(got.columns) == U.COLUMNS
        expected = want[want.customer_id == cid].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)
    assert client.get("/uplift/999999").status_code == 404


@needs_artifacts
@needs_scores
def test_uplift_uses_the_official_tier_not_the_recomputed_one(client, pack):
    """61 customers have a higher tier in the feature pack. 3098 is Bronze, and Silver in the pack."""
    rows, _, _ = pack
    recomputed = rows.set_index("customer_id").customer_tier
    tiers = pd.read_csv(TIERS).set_index("customer_id").customer_tier
    assert (recomputed.reindex(tiers.index) != tiers).sum() == 61
    assert recomputed[3098] == "Silver"
    body = client.get("/uplift/3098").json()
    v15 = next(o for o in body["offers"] if o["offer_code"] == "OFF-V15")
    assert body["customer_tier"] == "Bronze" and v15["tier_eligible"] == 0 and v15["uplift"] is None


@needs_artifacts
@needs_scores
def test_a_changed_tier_file_is_refused(pack, tmp_path):
    from app.pack import load_tiers
    rows, _, _ = pack
    assert len(load_tiers(TIERS, rows.customer_id)) == 80000
    with open(TIERS, "rb") as f:
        text = f.read()
    changed = tmp_path / "customer_tier.csv"
    for bad in (text.replace(b"0,Bronze", b"0,Platinum", 1), text.replace(b"\n", b"\r\n")):
        changed.write_bytes(bad)
        with pytest.raises(RuntimeError, match="not the released one"):
            load_tiers(str(changed), rows.customer_id)
    with pytest.raises(RuntimeError, match="same customers"):
        load_tiers(TIERS, rows.customer_id.iloc[1:])


@needs_scores
@needs_db
def test_the_tier_file_is_what_the_script_writes(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "customer_tier.csv"
    subprocess.run([sys.executable, os.path.join(HERE, "build_customer_tiers.py"), "--db", DB, "--out", str(out)],
                   check=True)
    with open(TIERS, "rb") as f:
        assert out.read_bytes() == f.read()
