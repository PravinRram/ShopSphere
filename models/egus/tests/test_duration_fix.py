"""Audit A4: the database trims 1,484 broken session durations to 4 hours; the fix blanks them.

Checks that the fix touches exactly those 1,484 sessions and nothing else, and that runs without
it (E4-E7, the deployed e7_v1) get exactly the inputs they were trained on.
Run: PYTHONPATH=src pytest -q tests/test_duration_fix.py   (needs SHOPSPHERE_DB, like the leakage tests)
"""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from shopsphere_dl.cutoff_rules import SNAPSHOT, load_tables
from shopsphere_dl.dataset import SnapshotRows, StaticPreprocessor
from shopsphere_dl.export import build_model
from shopsphere_dl.features_static import FEATURES, build
from shopsphere_dl.sequences import NUMERIC, NUMERIC_A4, EventStore, numeric_columns
from shopsphere_dl.snapshots import load_train_labels, snapshot_labels

DB = os.environ.get("SHOPSPHERE_DB", "shopsphere.db")
N_CAPPED = 1484                      # sessions over 5 h, trimmed to 4 h in shopsphere.db (audit A4)
FIVE_HOURS, FOUR_HOURS = 5 * 3600, 4 * 3600


@pytest.fixture(scope="module")
def tables():
    return load_tables(DB)


@pytest.fixture(scope="module")
def stores(tables):
    return EventStore.from_tables(tables), EventStore.from_tables(tables, duration_fix=True)


def test_exactly_the_capped_sessions_are_blanked(tables):
    s = tables.sessions
    flagged = s.duration_is_missing == 1
    assert flagged.sum() == N_CAPPED
    assert s.session_duration_clean.isna().sum() == N_CAPPED
    assert s.session_duration_clean[flagged].isna().all()
    # every other session keeps its duration, unchanged: raw, capped and clean all agree
    kept = s[~flagged]
    assert (kept.session_duration_clean == kept.session_duration).all()
    assert (kept.session_duration_clean == kept.session_duration_capped).all()


def test_blanked_sessions_are_the_ones_over_five_hours(tables):
    s = tables.sessions
    flagged = s.duration_is_missing == 1
    assert (s.session_duration_capped[flagged] == FOUR_HOURS).all()
    assert s.session_duration[flagged].min() > FIVE_HOURS            # 5.6 h and up: the separate cluster
    assert s.session_duration[~flagged].max() < FIVE_HOURS           # 2.8 h and down: the normal visits


def test_event_store_changes_only_the_capped_sessions(stores):
    old, new = stores
    assert old.numeric.shape[1] == len(NUMERIC) == 9
    assert new.numeric.shape[1] == len(NUMERIC_A4) == 10
    assert NUMERIC_A4[:len(NUMERIC)] == NUMERIC                       # existing columns keep their positions
    for name in ("customer_ids", "offsets", "day", "categorical"):  # same events, same order, same categories
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
    assert old.vocab == new.vocab
    dur = NUMERIC.index("log_duration")
    flag = new.numeric[:, NUMERIC_A4.index("duration_missing")]
    assert flag.sum() == N_CAPPED
    changed = (old.numeric != new.numeric[:, :len(NUMERIC)]).any(axis=1)
    assert changed.sum() == N_CAPPED and (changed == (flag == 1)).all()  # the 1,484 sessions, and no other event
    assert (new.numeric[flag == 1, dur] == 0).all()                    # blank, filled with 0 like a missing page count
    np.testing.assert_allclose(old.numeric[flag == 1, dur], np.log1p(FOUR_HOURS), rtol=1e-6)
    other = [j for j in range(len(NUMERIC)) if j != dur]
    np.testing.assert_array_equal(old.numeric[:, other], new.numeric[:, other])


def test_static_features_change_only_average_duration(tables):
    ids = load_train_labels(DB).customer_id
    old = build(tables, SNAPSHOT, ids).set_index("customer_id")
    new = build(tables, SNAPSHOT, ids, duration_fix=True).set_index("customer_id")
    assert list(old.columns) == list(new.columns) and (old.index == new.index).all()
    others = [f for f in FEATURES if f != "avg_session_duration_s"]
    pd.testing.assert_frame_equal(old[others], new[others])
    s = tables.sessions
    affected = set(s.customer_id[s.duration_is_missing == 1]) & set(ids)
    a, b = old.avg_session_duration_s, new.avg_session_duration_s
    changed = ~((a == b) | (a.isna() & b.isna()))
    assert set(changed[changed].index) == affected                    # exactly the customers with a capped session
    expected = s[s.customer_id.isin(affected)].groupby("customer_id").session_duration_clean.mean()
    pd.testing.assert_series_equal(b.loc[sorted(affected)], expected.loc[sorted(affected)], check_names=False)


def test_numeric_columns_follow_the_setting():
    assert numeric_columns() == NUMERIC and numeric_columns(False) == NUMERIC
    assert numeric_columns(True) == NUMERIC_A4


def test_a_fixed_store_trains_through_a_fixed_model(tables, stores):
    """An E8-style batch fits a model built from E8 settings, and does not fit one built from E7's."""
    _, new = stores
    labels = load_train_labels(DB).sample(500, random_state=0)
    rows = snapshot_labels(tables, labels, SNAPSHOT).merge(
        build(tables, SNAPSHOT, labels.customer_id, duration_fix=True).drop(columns="cutoff"), on="customer_id")
    prep = StaticPreprocessor().fit(rows)
    batch = SnapshotRows(rows, prep, new, 32).collate(list(range(64)))
    assert batch["seq_num"].shape == (64, 32, len(NUMERIC_A4))
    settings = dict(hidden=32, gru_layers=1, dropout=0.0, pooling="attention", use_static=True, use_sequence=True)
    torch.manual_seed(0)
    with torch.no_grad():
        logits = build_model(prep, new.vocab, {**settings, "duration_fix": True}).eval()(batch)
    assert logits.shape == (64,) and torch.isfinite(logits).all()
    with pytest.raises(RuntimeError):                                  # a 9-number model cannot read 10-number events
        with torch.no_grad():
            build_model(prep, new.vocab, settings).eval()(batch)
