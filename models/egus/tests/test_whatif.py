"""The feature contract and what-if scoring, against the real bundle and feature pack.

Needs BUNDLE_DIR and PACK_DIR (the two release zips, unpacked), as deploy/test_service.py does. The
last test also needs SHOPSPHERE_DB.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from shopsphere_dl import contract as C
from shopsphere_dl import predict
from shopsphere_dl.sequences import EventStore
from shopsphere_dl.whatif import MAX_VARIANTS, UnknownCustomer, WhatIf, WhatIfError

BUNDLE, PACK = os.environ.get("BUNDLE_DIR"), os.environ.get("PACK_DIR")
DB = os.environ.get("SHOPSPHERE_DB")
pytestmark = pytest.mark.skipif(not (BUNDLE and PACK), reason="BUNDLE_DIR and PACK_DIR not set")
CID = 33281                                                    # the top-ranked customer
VERSION = "e8_v1"


@pytest.fixture(scope="module")
def w():
    rows = pd.read_parquet(os.path.join(PACK, "rows.parquet"))
    with open(os.path.join(PACK, "vocab.json")) as f:
        vocab = json.load(f)
    with np.load(os.path.join(PACK, "events.npz")) as z:
        store = EventStore(*(z[k] for k in ("customer_ids", "offsets", "day", "numeric", "categorical")), vocab)
    return WhatIf(BUNDLE, rows, store)


# ------------------------------------------------------------------ contract

def test_committed_contract_is_what_the_code_generates(w):
    with open(os.path.join(PACK, "rows.parquet"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    fresh = C.build_contract(w.models, w.rows, VERSION, sha)
    assert json.loads(json.dumps(fresh)) == C.load_contract(VERSION)
    table = os.path.join(os.path.dirname(__file__), "..", "..", "..", "docs", "specs", f"feature_contract_{VERSION}.md")
    with open(table, encoding="utf-8") as f:
        assert f.read() == C.to_markdown(fresh)
    assert len(fresh["features"]) == 51


def test_every_real_customer_passes_every_check(w):
    """The rules describe the data only if no real customer breaks one."""
    assert len(w.rows) == 80000
    assert C.check_values(w.rows, w.contract) == []
    assert C.check_combinations(w.rows, w.regions) == []


@pytest.mark.skipif(not DB, reason="SHOPSPHERE_DB not set")
def test_event_features_are_exactly_those_that_move_with_the_events(w):
    """Rebuild 2,000 customers with half their sessions and orders gone: which features change?"""
    from dataclasses import replace
    from shopsphere_dl.cutoff_rules import SNAPSHOT, load_tables
    from shopsphere_dl.features_static import FEATURES, build
    t = load_tables(DB)
    ids = w.rows.customer_id.iloc[::40].tolist()
    half = replace(t, sessions=t.sessions[t.sessions.session_id % 2 == 0],
                   transactions=t.transactions[t.transactions.transaction_id % 2 == 0])
    a, b = (build(x, SNAPSHOT, ids, duration_fix=True)[FEATURES] for x in (t, half))
    moved = {c for c in FEATURES if not a[c].equals(b[c].astype(a[c].dtype))}
    # Deliveries belong to orders, so they move too, but the GRU is not shown them.
    deliveries = {f["name"] for f in w.contract["features"] if f["source"] == "deliveries"}
    assert moved - deliveries == w.about_events and len(w.about_events) == 24


# ------------------------------------------------------------------ scores

def test_unchanged_customer_gets_the_published_score(w):
    table = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "..", "..", "outputs", f"scores_{VERSION}.csv"))
    table = table.set_index("customer_id").score
    no_history = int(np.setdiff1d(w.rows.customer_id, w.store.customer_ids)[0])
    for cid in (CID, 16, no_history, 40000):
        out = w.score(cid, [{}])
        assert abs(out["baseline_score"] - table[cid]) < 1e-6
        assert out["variants"][0]["difference"] == 0


def test_variants_match_predict_score_on_a_hand_edited_row(w):
    values = [0.1, 0.4, 0.7]
    got = [v["score"] for v in w.score(CID, [{"loyalty_score": x} for x in values])["variants"]]
    for x, s in zip(values, got):
        row = w.rows[w.rows.customer_id == CID].assign(loyalty_score=x)
        want = predict.score(BUNDLE, None, [CID], rows=row, store=w.store, models=w.models, verbose=False)
        assert abs(want.score.iloc[0] - s) < 1e-6
    assert len(set(got)) == 3


def test_the_pack_is_not_modified_by_scoring(w):
    before = w.rows[w.rows.customer_id == CID].copy()
    w.score(CID, [{"age": None, "age_is_missing": 1}, {"email_opt_in": 0}])
    pd.testing.assert_frame_equal(before, w.rows[w.rows.customer_id == CID])


def test_warns_only_when_an_event_feature_is_changed(w):
    assert w.score(CID, [{"loyalty_score": 0.5}])["warnings"] == []
    out = w.score(CID, [{"total_pages_viewed": 10}])
    assert "total_pages_viewed" in out["warnings"][0] and out["events"] == "unchanged"


# ------------------------------------------------------------------ refusals

@pytest.mark.parametrize("change, message", [
    ({"age": -5}, "outside 18 to 78"),
    ({"loyalty_score": 99}, "outside 0.009 to 0.961"),
    ({"total_orders": -3}, "outside 0 to 184"),
    ({"loyalty_score": float("inf")}, "outside"),
    ({"customer_tier": "Diamond"}, "not one of Bronze"),
    ({"country_code": 3}, "not one of DE"),
    ({"age": "forty"}, "not a number"),
    ({"email_opt_in": True}, "not a number"),
    ({"total_support_tickets": 1.5}, "whole number"),
    ({"loyalty_score": None}, "cannot be blank"),
    ({"cutoff": "2025-06-30"}, "cutoff cannot be changed"),
    ({"snapshot_month": 12}, "snapshot_month cannot be changed"),
    ({"customer_id": 1}, "customer_id cannot be changed"),
    ({"shoe_size": 42}, "unknown feature"),
    ({"age": [30, 40]}, "not a single value"),
])
def test_bad_values_are_refused_in_both_modes(w, change, message):
    for mode in ("scenario", "explain"):
        with pytest.raises(WhatIfError, match="variant 1: .*" + message):
            w.score(CID, [{}, change], mode=mode)             # variant 0 is fine: the message must name 1


def test_impossible_combinations_are_refused_in_scenario_mode_only(w):
    for change, rule in [({"orders_last_30d": 11, "orders_last_90d": 0}, "orders_last_30d <= orders_last_90d"),
                         ({"age": None}, "age_is_missing"),
                         ({"high_priority_open_tickets": 1, "open_tickets_count": 0}, "high_priority_open_tickets <="),
                         ({"country_code": "FR"}, "one real region"),
                         ({"total_deliveries": 0}, "total_deliveries = total_orders")]:
        with pytest.raises(WhatIfError, match=rule):
            w.score(CID, [change])
        out = w.score(CID, [change], mode="explain")
        assert out["real_scenario"] is False and 0 <= out["variants"][0]["score"] <= 1


@pytest.mark.parametrize("at", [0, 1, 6, 9])
def test_the_message_names_the_first_bad_variant(w, at):
    changes = [{"loyalty_score": 0.5}] * at + [{"age": 500}] + [{"age": 600}] * (9 - at)
    with pytest.raises(WhatIfError, match=f"^variant {at}: age=500 "):
        w.score(CID, changes)


def test_unknown_customers_and_oversized_requests_are_refused(w):
    for cid in (900001, -1):
        with pytest.raises(UnknownCustomer):
            w.score(cid, [{}])
        with pytest.raises(UnknownCustomer):
            w.predict_fn(cid)
    for changes in ([], [{}] * (MAX_VARIANTS + 1)):
        with pytest.raises(WhatIfError, match="between 1 and 1000"):
            w.score(CID, changes)
    with pytest.raises(WhatIfError, match="mode"):
        w.score(CID, [{}], mode="anything")


# ------------------------------------------------------------------ the SHAP function

def test_predict_fn_agrees_with_score_and_splits_long_inputs(w):
    f, x = w.predict_fn(CID), w.matrix([CID, 16, 40000])
    assert list(x.columns) == w.features and x.shape == (3, 51)
    assert abs(f(x.iloc[[0]])[0] - w.score(CID, [{}])["baseline_score"]) < 1e-6
    # another customer's profile with this customer's events, through both routes
    other = w.rows.set_index("customer_id").loc[16, w.features]
    change = {k: (None if pd.isna(v) else v) for k, v in other.items()}
    assert abs(f(x.iloc[[1]])[0] - w.score(CID, [change], mode="explain")["variants"][0]["score"]) < 1e-6
    many = f(np.tile(x.to_numpy(), (400, 1)))                 # 1,200 rows: two chunks
    assert len(many) == 1200 and np.abs(many.reshape(400, 3) - many[:3]).max() < 1e-6


def test_predict_fn_refuses_bad_matrices(w):
    x = w.matrix([CID])
    for col, value, message in [("customer_tier", 9, "category position"), ("age", 500, "outside 18 to 78")]:
        with pytest.raises(WhatIfError, match=message):
            w.predict_fn(CID)(x.assign(**{col: value}))
