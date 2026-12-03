"""Write the weekly contact list with the age-fair allocation applied.

The service's /contact-list endpoint is the canonical way to produce this; the committed file is
a convenience snapshot so the agents are not blocked when the service is down.

    PYTHONPATH=models/egus/src:deploy python deploy/make_contact_list.py \
        --pack feature_pack --scores outputs/scores_e7_v1.csv --k 6709 --fair age \
        --out outputs/contact_list_e7_v1_k6709_age.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from app.main import GROUPINGS, age_band
from app.pack import load
from shopsphere_dl.fairness import allocate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True)
    p.add_argument("--scores", required=True)
    p.add_argument("--k", type=int, default=6709)
    p.add_argument("--fair", default="age", choices=["none", *GROUPINGS])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows, _, _ = load(a.pack, verify=False)
    scores = pd.read_csv(a.scores).set_index("customer_id")
    group = pd.Series(age_band(rows).values if a.fair == "age"
                      else rows[GROUPINGS[a.fair]].astype(str).values if a.fair != "none"
                      else "all", index=rows.customer_id.values).reindex(scores.index)

    if a.fair == "none":
        chosen = scores.score.nlargest(a.k).index
    else:
        chosen = scores.score[allocate(scores.score, group, a.k, alpha=a.alpha)] \
                       .sort_values(ascending=False).index

    out = scores.loc[chosen, ["score", "rank"]].copy()
    out["group"] = group.reindex(chosen).values
    out.insert(0, "list_position", range(1, len(out) + 1))
    out.reset_index().to_csv(a.out, index=False)
    print(f"{len(out):,} customers -> {a.out}")
    print(out.group.value_counts(normalize=True).mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
