"""The W3 uplift hand-over: the table's columns and rules, and a dummy that follows them.

    python -m shopsphere_dl.uplift --db shopsphere.db --out uplift_dummy_v0.csv.gz

One row per customer and offer, 80,000 x 7 = 560,000 rows. The uplift model does not exist yet, so
this writes SEEDED RANDOM NUMBERS in the agreed shape. They come from no data and mean nothing;
every row says is_dummy = 1 and model_version = uplift_dummy_v0. The real table will have the same
columns and must pass the same `validate`.

  customer_id          0 to 79,999
  offer_code           as in offer_catalogue
  tier_eligible        1 if the customer's tier may get the offer (offer_catalogue.eligible_tiers)
  estimable            0 if no model can estimate the offer: OFF-SRC was never sent (0 of 9,000 contacts)
  p_buy_14d_reminder   P(purchase within 14 days | reminder only, OFF-NONE)
  p_buy_14d_offer      P(purchase within 14 days | this offer)
  uplift               p_buy_14d_offer - p_buy_14d_reminder; can be negative
  uplift_low, _high    interval around uplift
  is_dummy             1 = invented numbers
  model_version        which model (or dummy) wrote the row

The five estimates are blank when tier_eligible = 0 or estimable = 0. OFF-NONE is the baseline, so
its uplift is exactly 0: "reminder sent", not "no contact". tier_eligible is the tier rule only;
consent, open complaints, the 30-day rule and OFF-SRC's service-failure condition are not checked.
"""
from __future__ import annotations

import argparse
import os
import sqlite3

import numpy as np
import pandas as pd

DUMMY_VERSION = "uplift_dummy_v0"
SEED = 20240930
N_CUSTOMERS = 80000
BASELINE = "OFF-NONE"
ALL = ("Bronze", "Silver", "Gold", "Platinum")
# offer_catalogue.eligible_tiers, written out because the service has no database.
# tests/test_uplift.py compares it with the catalogue.
ELIGIBLE_TIERS = {"OFF-FS": ALL, "OFF-V10": ALL, "OFF-V15": ("Silver", "Gold", "Platinum"),
                  "OFF-V20": ("Platinum",), "OFF-PTS2": ("Gold", "Platinum"), "OFF-SRC": ALL, BASELINE: ALL}
NOT_ESTIMABLE = ("OFF-SRC",)
ESTIMATES = ["p_buy_14d_reminder", "p_buy_14d_offer", "uplift", "uplift_low", "uplift_high"]
COLUMNS = ["customer_id", "offer_code", "tier_eligible", "estimable", *ESTIMATES, "is_dummy", "model_version"]


def load_tiers(db_path: str) -> pd.Series:
    """customers.customer_tier by customer_id: the official tier, which decides eligibility.

    Not the feature pack's customer_tier: that one is recomputed from spend and is higher for 61
    customers, who would be given offers they may not have.
    """
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    t = pd.read_sql_query("SELECT customer_id, customer_tier FROM customers", con)
    con.close()
    return t.set_index("customer_id").customer_tier


def _skeleton(tiers: pd.Series) -> pd.DataFrame:
    """The rows and the two flags, which a real table shares with the dummy."""
    unknown = set(tiers.unique()) - set(ALL)
    if unknown:
        raise ValueError(f"unknown customer_tier: {unknown}")
    offers = list(ELIGIBLE_TIERS)
    df = pd.DataFrame({"customer_id": np.repeat(tiers.index.to_numpy(), len(offers)),
                       "offer_code": np.tile(offers, len(tiers))})
    ok = np.column_stack([tiers.isin(ELIGIBLE_TIERS[o]).to_numpy() for o in offers])
    df["tier_eligible"] = ok.ravel().astype(int)
    df["estimable"] = (~df.offer_code.isin(NOT_ESTIMABLE)).astype(int)
    return df


def make_dummy(tiers: pd.Series, seed: int = SEED) -> pd.DataFrame:
    """The dummy table for the customers in `tiers` (customer_id -> customer_tier).

    A customer's numbers depend on the seed and their id only, so any subset matches the full table.
    """
    df = _skeleton(tiers)
    offers = list(ELIGIBLE_TIERS)
    rng = np.random.default_rng(seed)
    cid = tiers.index.to_numpy()
    reminder = rng.uniform(0.02, 0.40, N_CUSTOMERS)[cid].round(4)
    p = np.repeat(reminder, len(offers))
    change = rng.uniform(-0.06, 0.12, (N_CUSTOMERS, len(offers)))[cid].ravel()
    half = rng.uniform(0.03, 0.12, (N_CUSTOMERS, len(offers)))[cid].ravel()
    base = (df.offer_code == BASELINE).to_numpy()
    offer = np.where(base, p, np.clip(p + change, 0.001, 0.999)).round(4)
    df["p_buy_14d_reminder"], df["p_buy_14d_offer"] = p, offer
    df["uplift"] = (offer - p).round(4)
    df["uplift_low"] = np.where(base, 0.0, df.uplift - half).round(4)
    df["uplift_high"] = np.where(base, 0.0, df.uplift + half).round(4)
    df.loc[(df.tier_eligible == 0) | (df.estimable == 0), ESTIMATES] = np.nan
    df["is_dummy"], df["model_version"] = 1, DUMMY_VERSION
    validate(df, tiers)
    return df[COLUMNS]


def validate(df: pd.DataFrame, tiers: pd.Series) -> None:
    """Raise if `df` breaks the contract. The real uplift table has to pass this too."""
    def need(ok, why):
        if not ok:
            raise ValueError(f"uplift table: {why}")

    need(set(COLUMNS) == set(df.columns), f"columns differ: {set(COLUMNS) ^ set(df.columns)}")
    want = _skeleton(tiers).set_index(["customer_id", "offer_code"])
    got = df.set_index(["customer_id", "offer_code"])
    need(got.index.is_unique and len(got) == len(want) and got.index.isin(want.index).all(),
         "needs exactly one row per customer and offer")
    got = got.loc[want.index]
    for flag in ("tier_eligible", "estimable"):
        need((got[flag] == want[flag]).all(), f"{flag} is wrong")
    usable = (got.tier_eligible == 1) & (got.estimable == 1)
    need(got.loc[usable, ESTIMATES].notna().all(axis=None), "an eligible offer has no estimate")
    need(got.loc[~usable, ESTIMATES].isna().all(axis=None), "an ineligible or not estimable offer has an estimate")
    u = got[usable]
    need(u[ESTIMATES[:2]].stack().between(0, 1).all(), "a probability is outside 0 to 1")
    need(((u.p_buy_14d_offer - u.p_buy_14d_reminder - u.uplift).abs() < 1.5e-4).all(),
         "uplift is not p_buy_14d_offer - p_buy_14d_reminder")
    need(((u.uplift_low <= u.uplift) & (u.uplift <= u.uplift_high)).all(), "uplift is outside its interval")
    need((u.groupby("customer_id").p_buy_14d_reminder.nunique() == 1).all(), "a customer has two baselines")
    need((u.xs(BASELINE, level="offer_code")[["uplift", "uplift_low", "uplift_high"]] == 0).all(axis=None),
         f"{BASELINE} is the baseline and must have uplift 0")
    need(got.model_version.nunique() == 1 and got.is_dummy.nunique() == 1, "mixes versions, or dummy and real rows")
    need(("dummy" in got.model_version.iloc[0]) == (got.is_dummy.iloc[0] == 1),
         "is_dummy and model_version disagree about whether this is a dummy")


def main():
    p = argparse.ArgumentParser(description="Write the DUMMY uplift table (random numbers).")
    p.add_argument("--db", required=True)
    p.add_argument("--out", default=f"{DUMMY_VERSION}.csv.gz")
    a = p.parse_args()
    if DUMMY_VERSION not in os.path.basename(a.out):
        p.error(f"the file name must contain {DUMMY_VERSION}, so nobody takes it for a real estimate")
    df = make_dummy(load_tiers(a.db))
    df.to_csv(a.out, index=False, lineterminator="\n")
    print(f"DUMMY table, random numbers: {len(df):,} rows ({int(df.tier_eligible.sum()):,} tier-eligible) "
          f"written to {a.out}")


if __name__ == "__main__":
    main()
