"""The W3 uplift contract: the dummy follows it, and `validate` catches a table that does not.

uplift_dummy_v0_sample.csv holds 15 customers (105 rows) cut from the full dummy: all four tiers,
and two customers (3098, 3687) whose recomputed tier in the feature pack is higher than their
official one. RANDOM NUMBERS, not estimates. The database tests skip without SHOPSPHERE_DB.
"""
import os

import numpy as np
import pandas as pd
import pytest

from shopsphere_dl import uplift as U

DB = os.environ.get("SHOPSPHERE_DB", "shopsphere.db")
needs_db = pytest.mark.skipif(not os.path.exists(DB), reason="no database")
SAMPLE = os.path.join(os.path.dirname(__file__), "uplift_dummy_v0_sample.csv")
TIERS = pd.Series({0: "Bronze", 1: "Bronze", 2: "Bronze", 4: "Bronze", 3: "Silver", 10: "Silver", 19: "Silver",
                   17: "Gold", 20: "Gold", 34: "Gold", 6: "Platinum", 22: "Platinum", 28: "Platinum",
                   3098: "Bronze", 3687: "Silver"}).sort_index()


@pytest.fixture
def dummy():
    return U.make_dummy(TIERS)


def test_sample_is_what_the_generator_writes(dummy):
    assert len(dummy) == 105
    pd.testing.assert_frame_equal(pd.read_csv(SAMPLE), dummy, check_dtype=False)


def test_every_row_says_it_is_a_dummy(dummy):
    assert (dummy.is_dummy == 1).all() and (dummy.model_version == "uplift_dummy_v0").all()


def test_eligibility_baseline_and_blanks(dummy):
    allowed = dummy[dummy.tier_eligible == 1].groupby("customer_id").offer_code.apply(set)
    assert allowed[0] == {"OFF-NONE", "OFF-FS", "OFF-V10", "OFF-SRC"}                  # Bronze
    assert allowed[3] == allowed[0] | {"OFF-V15"}                                      # Silver
    assert allowed[17] == allowed[3] | {"OFF-PTS2"}                                    # Gold
    assert allowed[6] == set(U.ELIGIBLE_TIERS)                                         # Platinum: all seven
    assert dummy[dummy.offer_code == "OFF-SRC"][U.ESTIMATES].isna().all(axis=None)
    assert (dummy[dummy.offer_code == "OFF-NONE"].uplift == 0).all()
    assert (dummy.uplift < 0).any(), "the optimiser must meet negative uplift before the real model does"


@pytest.mark.parametrize("change, message", [
    (lambda d: d.drop(columns="uplift_low"), "columns differ"),
    (lambda d: d.iloc[:-1], "one row per customer and offer"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "one row per customer and offer"),
    (lambda d: d.assign(tier_eligible=1), "tier_eligible is wrong"),
    (lambda d: d.assign(uplift=d.uplift + 0.01), "uplift is not"),
    (lambda d: d.assign(uplift_high=d.uplift_low - 0.01), "outside its interval"),
    (lambda d: d.assign(p_buy_14d_offer=d.p_buy_14d_offer.fillna(0.5)), "has an estimate"),
    (lambda d: d.assign(uplift=d.uplift.where(d.customer_id != 0)), "has no estimate"),
    (lambda d: d.assign(is_dummy=0), "disagree about whether this is a dummy"),
    (lambda d: d.assign(model_version="uplift_v1"), "disagree about whether this is a dummy"),
    (lambda d: d.assign(is_dummy=[0] + [1] * (len(d) - 1)), "mixes versions"),
])
def test_validate_refuses(dummy, change, message):
    U.validate(dummy.sample(frac=1, random_state=0), TIERS)                            # row order is free
    with pytest.raises(ValueError, match=message):
        U.validate(change(dummy), TIERS)


@needs_db
def test_offers_and_tiers_match_the_offer_catalogue():
    import sqlite3
    con = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    cat = pd.read_sql_query("SELECT offer_code, eligible_tiers FROM offer_catalogue", con)
    sent = pd.read_sql_query("SELECT DISTINCT offer_code FROM retention_contact_history", con)
    con.close()
    want = {r.offer_code: set(U.ALL) if r.eligible_tiers == "All" else {t.strip() for t in r.eligible_tiers.split(",")}
            for r in cat.itertuples()}
    assert want == {o: set(t) for o, t in U.ELIGIBLE_TIERS.items()}
    assert set(cat.offer_code) - set(sent.offer_code) == set(U.NOT_ESTIMABLE)


@needs_db
def test_full_dummy_and_its_sample():
    tiers = U.load_tiers(DB)
    full = U.make_dummy(tiers)                                                         # validates itself
    assert len(full) == 560000 and full.tier_eligible.sum() == 371166
    assert tiers.loc[TIERS.index].equals(TIERS.rename("customer_tier").rename_axis("customer_id").astype(tiers.dtype))
    part = full[full.customer_id.isin(TIERS.index)].reset_index(drop=True)
    pd.testing.assert_frame_equal(part, U.make_dummy(TIERS), check_dtype=False)


@needs_db
def test_the_dummy_carries_no_signal_about_customers():
    """It is drawn from the id alone: the baseline must not differ between tiers."""
    tiers = U.load_tiers(DB)
    d = U.make_dummy(tiers)
    base = d[d.offer_code == U.BASELINE].set_index("customer_id").p_buy_14d_reminder
    means = base.groupby(tiers).mean()
    assert np.ptp(means.to_numpy()) < 0.01, "in the data Platinum buys about 10 times as often as Bronze"
