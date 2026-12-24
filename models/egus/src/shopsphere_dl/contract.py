"""The feature contract: what each of the model's 51 profile features is, and what values it takes.

    python -m shopsphere_dl.contract --bundle models/e8_v1 --pack feature_pack --model-version e8_v1 \\
        --out src/shopsphere_dl/feature_contract_e8_v1.json --table feature_contract_e8_v1.md

Generated, not typed: names, order and category lists come from the bundle's own preprocessors;
types, ranges and blanks come from the feature pack the service scores from. Only NOTES below is
written by hand (where a feature comes from and what it means), and building the contract fails if
a feature has no note or a note has no feature.

`check_values` and `check_combinations` apply the contract. Values must lie in the range seen over
all 80,000 customers on 30 Sep 2024: outside it the preprocessor silently clips a number to the end
of its range and turns an unknown category into "unseen", so the score would be for another input.

Who may change a feature (its "role") is not in the contract yet: the roles are still provisional.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from .cutoff_rules import SNAPSHOT
from .features_static import TIER_BANDS, TIER_NAMES

# feature: (source, meaning). "events" = summarises the sessions and orders the GRU also reads.
NOTES = {
    "age": ("profile", "Age in years; blank if unknown"),
    "age_is_missing": ("profile", "1 if age is unknown"),
    "country_code": ("profile", "Country"),
    "customer_tier": ("events", "Tier recomputed from order value in the 12 months to 30 Sep 2024. "
                                "For offer eligibility use customers.customer_tier instead"),
    "account_age_days": ("profile", "Days since signup"),
    "total_orders": ("events", "Orders, all time"),
    "total_spend_usd": ("events", "Order value, all time (USD)"),
    "avg_order_value": ("events", "Mean order value (USD); 0 if no orders"),
    "max_order_value": ("events", "Largest order (USD); 0 if no orders"),
    "total_items_bought": ("events", "Items bought, all time"),
    "discounted_orders_count": ("events", "Orders with a discount"),
    "high_value_orders_count": ("events", "Orders above $250"),
    "orders_last_30d": ("events", "Orders in the last 30 days"),
    "orders_last_90d": ("events", "Orders in the last 90 days"),
    "recency_days": ("events", "Days since the last order; blank if none"),
    "total_sessions": ("events", "Site visits, all time"),
    "total_pages_viewed": ("events", "Pages viewed, all time (visits with a known count)"),
    "sessions_pages_missing": ("events", "Visits whose page count is unknown"),
    "total_cart_additions": ("events", "Cart additions, all time"),
    "total_bounced_sessions": ("events", "Visits that bounced"),
    "avg_session_duration_s": ("events", "Mean visit length (seconds); blank if none is known"),
    "sessions_last_30d": ("events", "Visits in the last 30 days"),
    "sessions_last_90d": ("events", "Visits in the last 90 days"),
    "days_since_last_session": ("events", "Days since the last visit; blank if none"),
    "total_deliveries": ("deliveries", "Deliveries, all time; always equal to total_orders"),
    "late_deliveries_count": ("deliveries", "Deliveries 1+ day after the promised date"),
    "lost_packages_count": ("deliveries", "Parcels known to be lost"),
    "avg_delay_days": ("deliveries", "Mean delivery delay (days); blank if none is known"),
    "total_support_tickets": ("tickets", "Support tickets, all time"),
    "open_tickets_count": ("tickets", "Tickets open on 30 Sep 2024"),
    "high_priority_open_tickets": ("tickets", "Open tickets with High priority"),
    "avg_csat_score": ("tickets", "Mean satisfaction score (1-5); blank if never rated"),
    "retention_contacts_count": ("retention", "Retention contacts received, Jul-Sep 2024"),
    "retention_redeemed_count": ("retention", "Of those, offers redeemed (contacts up to 16 Sep)"),
    "retention_purchased_count": ("retention", "Of those, followed by a purchase within 14 days "
                                               "(contacts up to 16 Sep)"),
    "discount_order_ratio": ("events", "discounted_orders_count / total_orders; 0 if no orders"),
    "bounce_rate": ("events", "total_bounced_sessions / total_sessions; 0 if no visits"),
    "cart_abandonment_ratio": ("events", "1 - total_orders / total_cart_additions, kept within 0-1; "
                                         "0 if no cart additions"),
    "is_inactive_90d": ("events", "1 if no order and no visit in the last 90 days"),
    "loyalty_score": ("crm", "CRM engagement index (0-1), as at 30 Sep 2024"),
    "email_open_rate": ("crm", "Share of emails opened; blank if unknown"),
    "email_open_rate_is_missing": ("crm", "1 if email_open_rate is unknown"),
    "avg_review_score": ("crm", "Mean product review score (1-5)"),
    "email_opt_in": ("preferences", "1 if the customer accepts email"),
    "sms_opt_in": ("preferences", "1 if the customer accepts SMS"),
    "do_not_contact": ("preferences", "1 if the customer must not be contacted"),
    "average_income": ("region", "Average income in the customer's region"),
    "urban_ratio": ("region", "Urban share of the region"),
    "internet_penetration": ("region", "Internet access in the region"),
    "preferred_channel": ("preferences", "Channel the customer prefers"),
    "region_tier": ("region", "Region tier"),
}
REGION = ["average_income", "urban_ratio", "internet_penetration", "region_tier", "country_code"]


def contract_path(model_version: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), f"feature_contract_{model_version}.json")


def load_contract(model_version: str) -> dict:
    with open(contract_path(model_version)) as f:
        return json.load(f)


def names(contract: dict) -> list[str]:
    """The 51 feature names in the model's order: numeric first, then categorical."""
    return [f["name"] for f in contract["features"]]


def build_contract(models: list[dict], rows: pd.DataFrame, model_version: str, rows_sha256: str) -> dict:
    """`models` from predict.load_models, `rows` the feature pack's static rows."""
    numeric, categorical = models[0]["prep"]._num, models[0]["prep"]._cat
    for m in models:                                          # every fold must read the same columns
        assert (m["prep"]._num, m["prep"]._cat) == (numeric, categorical), m["name"]
    features = numeric + categorical
    assert set(features) == set(NOTES), f"features and NOTES differ: {set(features) ^ set(NOTES)}"
    assert (pd.to_datetime(rows.cutoff) == SNAPSHOT).all(), "the pack is not the 30 Sep 2024 snapshot"

    out = []
    for i, name in enumerate(features):
        source, meaning = NOTES[name]
        f = {"name": name, "position": i, "source": source, "meaning": meaning}
        if name in categorical:
            values = sorted(rows[name].astype(str).unique())
            for m in models:                                  # an unseen category would score as code 0
                assert set(values) <= set(m["prep"].vocab[name]), (name, m["name"])
            f |= {"type": "category", "categories": values, "blank_allowed": False}
        else:
            x = rows[name].astype(float)
            whole = bool((x.dropna() % 1 == 0).all())
            lo, hi = float(x.min()), float(x.max())
            f |= {"type": "integer" if whole else "number", "min": int(lo) if whole else lo,
                  "max": int(hi) if whole else hi, "blank_allowed": bool(x.isna().any()),
                  "blank_customers": int(x.isna().sum())}
        out.append(f)
    return {"model_version": model_version, "snapshot": str(SNAPSHOT.date()),
            "customers": int(len(rows)), "rows_sha256": rows_sha256,
            "ranges": "lowest and highest value over all customers at the snapshot", "features": out}


def check_values(df: pd.DataFrame, contract: dict) -> list[str]:
    """Problems with single values: type, range, category, blanks. Empty list = fine."""
    problems = []
    for f in contract["features"]:
        n = f["name"]
        if n not in df:
            continue
        x = df[n]
        blank = x.isna()
        if blank.any() and not f["blank_allowed"]:
            problems.append(f"{n} cannot be blank")
        if f["type"] == "category":
            bad = x[~blank & ~x.isin(f["categories"])]
            if len(bad):
                problems.append(f"{n}={bad.iloc[0]!r} is not one of {', '.join(f['categories'])}")
            continue
        num = pd.to_numeric(x, errors="coerce").astype(float)
        text = ~blank & (num.isna() | x.map(lambda v: isinstance(v, (str, bool, np.bool_))))
        if text.any():
            problems.append(f"{n}={x[text].iloc[0]!r} is not a number")
            continue
        out = num[(num < f["min"]) | (num > f["max"])]
        if len(out):
            problems.append(f"{n}={out.iloc[0]:g} is outside {f['min']:g} to {f['max']:g}, the range over "
                            f"the {contract['customers']:,} customers")
        elif f["type"] == "integer" and (num.dropna() % 1 != 0).any():
            problems.append(f"{n} must be a whole number")
    return problems


def check_combinations(r: pd.DataFrame, regions: set) -> list[str]:
    """Rules between features that no real customer breaks (tested on all 80,000). Full rows only.

    `regions` is the set of real (REGION columns) tuples. Returns the rules that at least one row breaks.
    """
    def ratio(a, b):
        return np.where(b > 0, a / b.where(b > 0), 0.0)

    def far(a, b, tol):
        return (a - b).abs() > tol

    no_orders, no_sessions = r.total_orders == 0, r.total_sessions == 0
    order_totals = ["total_spend_usd", "avg_order_value", "max_order_value", "total_items_bought"]
    abandoned = np.where(r.total_cart_additions > 0,
                         np.clip(1 - ratio(r.total_orders, r.total_cart_additions), 0, 1), 0.0)
    floor = r.customer_tier.map(dict(zip(TIER_NAMES, [0.0] + TIER_BANDS[1:-1]))).astype(float)
    broken = {
        "orders_last_30d <= orders_last_90d <= total_orders":
            (r.orders_last_30d > r.orders_last_90d) | (r.orders_last_90d > r.total_orders),
        "sessions_last_30d <= sessions_last_90d <= total_sessions":
            (r.sessions_last_30d > r.sessions_last_90d) | (r.sessions_last_90d > r.total_sessions),
        "recency_days is blank exactly when total_orders is 0": r.recency_days.isna() != no_orders,
        "days_since_last_session is blank exactly when total_sessions is 0":
            r.days_since_last_session.isna() != no_sessions,
        "recency_days agrees with orders_last_30d and orders_last_90d":
            ((r.recency_days <= 29) != (r.orders_last_30d > 0)) | ((r.recency_days <= 89) != (r.orders_last_90d > 0)),
        "days_since_last_session agrees with sessions_last_30d and sessions_last_90d":
            ((r.days_since_last_session <= 29) != (r.sessions_last_30d > 0))
            | ((r.days_since_last_session <= 89) != (r.sessions_last_90d > 0)),
        "no order or visit before signup (account_age_days)":
            (r.recency_days > r.account_age_days) | (r.days_since_last_session > r.account_age_days),
        "age_is_missing is 1 exactly when age is blank": r.age.isna() != (r.age_is_missing == 1),
        "email_open_rate_is_missing is 1 exactly when email_open_rate is blank":
            r.email_open_rate.isna() != (r.email_open_rate_is_missing == 1),
        "order totals are 0 when total_orders is 0": no_orders & (r[order_totals] != 0).any(axis=1),
        "avg_order_value = total_spend_usd / total_orders":
            far(r.avg_order_value, ratio(r.total_spend_usd, r.total_orders), 0.01),
        "avg_order_value <= max_order_value <= total_spend_usd":
            (r.avg_order_value > r.max_order_value + 0.01) | (r.max_order_value > r.total_spend_usd + 0.01),
        "total_items_bought >= total_orders": r.total_items_bought < r.total_orders,
        "discounted and high-value orders <= total_orders":
            (r.discounted_orders_count > r.total_orders) | (r.high_value_orders_count > r.total_orders),
        "high_value_orders_count > 0 exactly when max_order_value > 250":
            (r.max_order_value > 250) != (r.high_value_orders_count > 0),
        "total_spend_usd is at least the customer_tier threshold": r.total_spend_usd < floor - 0.01,
        "bounced and page-missing visits <= total_sessions":
            (r.total_bounced_sessions > r.total_sessions) | (r.sessions_pages_missing > r.total_sessions),
        "pages, cart additions and visit length are empty when total_sessions is 0":
            no_sessions & ((r.total_pages_viewed != 0) | (r.total_cart_additions != 0)
                           | r.avg_session_duration_s.notna()),
        "discount_order_ratio = discounted_orders_count / total_orders":
            far(r.discount_order_ratio, ratio(r.discounted_orders_count, r.total_orders), 0.005),
        "bounce_rate = total_bounced_sessions / total_sessions":
            far(r.bounce_rate, ratio(r.total_bounced_sessions, r.total_sessions), 0.005),
        "cart_abandonment_ratio = 1 - total_orders / total_cart_additions":
            far(r.cart_abandonment_ratio, abandoned, 0.005),
        "is_inactive_90d is 1 exactly when there is no order or visit in 90 days":
            (r.is_inactive_90d == 1) != ((r.orders_last_90d == 0) & (r.sessions_last_90d == 0)),
        "total_deliveries = total_orders": r.total_deliveries != r.total_orders,
        "late + lost deliveries <= total_deliveries":
            r.late_deliveries_count + r.lost_packages_count > r.total_deliveries,
        "avg_delay_days is known when a delivery was late, and blank with no deliveries":
            ((r.late_deliveries_count > 0) & r.avg_delay_days.isna())
            | ((r.total_deliveries == 0) & r.avg_delay_days.notna()),
        "high_priority_open_tickets <= open_tickets_count <= total_support_tickets":
            (r.high_priority_open_tickets > r.open_tickets_count) | (r.open_tickets_count > r.total_support_tickets),
        "avg_csat_score needs a closed ticket":
            r.avg_csat_score.notna() & (r.total_support_tickets <= r.open_tickets_count),
        "retention redemptions <= purchases <= contacts":
            (r.retention_redeemed_count > r.retention_purchased_count)
            | (r.retention_purchased_count > r.retention_contacts_count),
        "region columns and country_code belong to one real region":
            pd.Series([t not in regions for t in r[REGION].itertuples(index=False, name=None)], index=r.index),
    }
    return [rule for rule, bad in broken.items() if bad.any()]


def to_markdown(c: dict) -> str:
    lines = [f"# Feature contract — `{c['model_version']}`", "",
             "Generated by `shopsphere_dl/contract.py` from the model bundle and the feature pack. "
             "Do not edit by hand.", "",
             f"The {len(c['features'])} profile features the model reads, as at {c['snapshot']}. Ranges are the "
             f"{c['ranges']} ({c['customers']:,}). Source `events` means the feature summarises the same sessions "
             "and orders the GRU reads as a sequence.", "",
             "Who may change each feature (staff, the customer, nobody) is still being agreed and is not listed.", "",
             "| # | Feature | Type | Range or categories | Blank | Source | Meaning |", "|---|---|---|---|---|---|---|"]
    for f in c["features"]:
        rng = ", ".join(f["categories"]) if f["type"] == "category" else f"{f['min']:.7g} to {f['max']:.7g}"
        blank = f"yes ({f['blank_customers']:,})" if f["blank_allowed"] else "no"
        lines.append(f"| {f['position'] + 1} | `{f['name']}` | {f['type']} | {rng} | {blank} | {f['source']} | "
                     f"{f['meaning']} |")
    return "\n".join(lines) + "\n"


def main():
    from .predict import load_models
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--model-version", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--table", default=None, help="also write the readable table (markdown)")
    a = p.parse_args()
    path = os.path.join(a.pack, "rows.parquet")
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(a.pack, "vocab.json")) as f:
        models = load_models(a.bundle, json.load(f))
    c = build_contract(models, pd.read_parquet(path), a.model_version, sha)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(c, f, indent=1)
        f.write("\n")
    if a.table:
        with open(a.table, "w", encoding="utf-8", newline="\n") as f:
            f.write(to_markdown(c))
    print(f"{len(c['features'])} features written to {a.out}")


if __name__ == "__main__":
    main()
