"""Write customer_tier.csv: each customer's official loyalty tier, for the service's /uplift endpoint.

Offer eligibility depends on `customers.customer_tier`. The service has no database, and the feature
pack's `customer_tier` is not the same thing: it is recomputed from 12-month spend and is higher for
61 customers, who would be shown offers they may not have. So the official column travels as its own
small file, an asset on the model's GitHub Release. Its sha256 is pinned in `app/pack.py`.

    python deploy/build_customer_tiers.py --db shopsphere.db --out customer_tier.csv
"""
from __future__ import annotations

import argparse
import hashlib

from shopsphere_dl.uplift import load_tiers


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--out", default="customer_tier.csv")
    a = p.parse_args()
    # Sorted, with \n line ends on every platform, so the same database always gives the same hash.
    text = load_tiers(a.db).sort_index().to_csv(lineterminator="\n").encode()
    with open(a.out, "wb") as f:
        f.write(text)
    print(f"{a.out}: {text.count(b'\n') - 1:,} customers, {len(text):,} bytes, sha256 {hashlib.sha256(text).hexdigest()}")


if __name__ == "__main__":
    main()
