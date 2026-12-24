"""predict.score encodes each customer's events once and reuses them for that customer's rows.

That is only a speed-up if no score changes. These tests compare it with the long way round: every
row scored in a call of its own, so nothing is shared.

Needs the bundle (SHOPSPHERE_BUNDLE) and the database (SHOPSPHERE_DB), like test_predict.py.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from shopsphere_dl import predict
from shopsphere_dl.cutoff_rules import SNAPSHOT, load_tables
from shopsphere_dl.features_extra import add_extra, load_extra
from shopsphere_dl.features_static import build
from shopsphere_dl.sequences import EventStore

DB = os.environ.get("SHOPSPHERE_DB", "shopsphere.db")
BUNDLE = os.environ.get("SHOPSPHERE_BUNDLE", "models/e4t_v1")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(BUNDLE, "manifest.json")),
                                reason="no exported bundle")


@pytest.fixture(scope="module")
def env():
    with open(os.path.join(BUNDLE, "manifest.json")) as f:
        cfg = json.load(f)["settings"]
    fix = cfg.get("duration_fix", False)
    tables = load_tables(DB)
    store = EventStore.from_tables(tables, duration_fix=fix)
    n = np.diff(store.offsets)
    longest = int(store.customer_ids[n.argmax()])                      # the longest event history
    none = int(np.setdiff1d(tables.customers.customer_id, store.customer_ids)[0])   # no events at all
    ids = [longest, none, *map(int, store.customer_ids[[10, 2000, 40000]])]
    rows = build(tables, SNAPSHOT, ids, duration_fix=fix)
    if cfg.get("extra"):
        rows = add_extra(rows, load_extra(DB), cfg["extra"])
    return ids, rows, store, predict.load_models(BUNDLE, store.vocab, max_models=3)


def _score(env, ids, rows):
    return predict.score(BUNDLE, None, ids, rows=rows, store=env[2], models=env[3], verbose=False)


def _variants(rows, n):
    v = rows.loc[rows.index.repeat(n)].reset_index(drop=True)
    v["account_age_days"] = np.linspace(30, 1000, len(v))              # every row different
    return v


def test_variants_match_scoring_each_row_alone(env):
    """Mixed batch: several customers, several variants each, one of them with no history."""
    ids, rows, *_ = env
    v = _variants(rows, 6)
    got = _score(env, ids, v)
    want = [v[v.customer_id == c].iloc[[i]] for c in ids for i in range(6)]
    want = np.array([_score(env, [int(w.customer_id.iloc[0])], w).score.iloc[0] for w in want])
    assert list(got.customer_id) == [c for c in ids for _ in range(6)]
    assert np.abs(got.score.to_numpy() - want).max() < 1e-6            # float32 rounding only
    assert got.score.nunique() == len(v), "the variants must not all get the same score"


def test_a_repeated_id_still_gets_one_score_per_request(env):
    """POST /scores with the same id twice returned two equal scores before; it still must."""
    ids, rows, *_ = env
    out = _score(env, [ids[2], ids[0], ids[2]], rows)
    assert list(out.customer_id) == [ids[2], ids[0], ids[2]]
    assert out.score.iloc[0] == out.score.iloc[2]


def test_events_are_encoded_once_per_customer_and_model(env, monkeypatch):
    ids, rows, _, models = env
    seen = []
    for m in models:
        real = m["net"].encode_events
        monkeypatch.setattr(m["net"], "encode_events",
                            lambda b, real=real: (seen.append(len(b["seq_len"])), real(b))[1])
    _score(env, ids, _variants(rows, 50))
    assert seen == [len(ids)] * len(models)


def test_batch_boundaries_do_not_matter(env):
    ids, rows, store, models = env
    v = _variants(rows, 7)
    a = predict.score(BUNDLE, None, ids, rows=v, store=store, models=models, verbose=False)
    b = predict.score(BUNDLE, None, ids, rows=v, store=store, models=models, verbose=False, batch_size=3)
    assert np.abs(a.score - b.score).max() < 1e-6
