"""Build the feature pack the deployed service scores from, so the container never needs the database.

The snapshot is fixed at 30 Sep 2024 and no new customers arrive, so every input the model reads
can be computed once, here, and frozen. The pack holds exactly what `predict.score` would have
built from the database:

  rows.parquet   the raw static feature rows (before any per-fold preprocessing)
  events.npz     the EventStore arrays, serialised verbatim
  vocab.json     the event category lists, used to check the bundle still matches
  manifest.json  snapshot date, counts and SHA-256 of each file

Nothing is transformed or re-encoded on the way in: the arrays written here are the arrays
`EventStore.from_tables` produced. That is deliberate — the service must be able to claim it
scores the same inputs as training, and a dtype change would weaken the claim for no real gain.

The pack is built for one bundle and takes its settings from that bundle's manifest: the extra
feature groups, and `duration_fix` (audit A4, E8 onwards: the 1,484 capped session durations
blank and flagged, so 10 numbers per event instead of 9). It records both in its own manifest,
and the service refuses to start if they disagree with the bundle it is given.

    python deploy/build_feature_pack.py --db shopsphere.db --bundle models/e8_v1 --out feature_pack
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time

import numpy as np
import pandas as pd

from shopsphere_dl.cutoff_rules import SNAPSHOT, load_tables
from shopsphere_dl.features_extra import add_extra, load_extra
from shopsphere_dl.features_static import build
from shopsphere_dl.predict import customer_ids
from shopsphere_dl.sequences import EventStore


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.environ.get("SHOPSPHERE_DB", "shopsphere.db"))
    p.add_argument("--bundle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--verify-sample", type=int, default=500,
                   help="rebuild this many customers straight from the database and compare")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.bundle, "manifest.json")) as f:
        manifest = json.load(f)
    extra = manifest["settings"].get("extra", "")
    duration_fix = bool(manifest["settings"].get("duration_fix", False))   # absent before E8

    t0 = time.time()
    tables = load_tables(a.db)
    store = EventStore.from_tables(tables, duration_fix=duration_fix)
    ids = customer_ids(a.db, "all")
    rows = build(tables, SNAPSHOT, ids, duration_fix=duration_fix)
    if extra:
        rows = add_extra(rows, load_extra(a.db), extra)
    rows["target"] = 0                      # placeholder column SnapshotRows expects
    print(f"built {len(rows):,} rows and {len(store.day):,} events ({store.numeric.shape[1]} numbers each, "
          f"duration_fix={duration_fix}) in {time.time() - t0:.0f}s", flush=True)

    # The pack must be a faithful subset-able copy: scoring a few customers from it has to give
    # the same inputs as asking the database for just those customers. Check that, do not assume it.
    if a.verify_sample:
        sample = ids[:: max(1, len(ids) // a.verify_sample)][: a.verify_sample]
        direct = build(tables, SNAPSHOT, sample, duration_fix=duration_fix)
        if extra:
            direct = add_extra(direct, load_extra(a.db), extra)
        left = rows[rows.customer_id.isin(sample)].sort_values("customer_id").reset_index(drop=True)
        right = direct.sort_values("customer_id").reset_index(drop=True)
        right["target"] = 0
        assert list(left.columns) == list(right.columns), "column sets differ"
        # Values must match exactly. Dtypes need not: pandas infers them per subset, so a
        # missing-flag column that is int64 over all 80,000 rows can be float64 over 500 of
        # them. StaticPreprocessor.transform casts every numeric column with .astype(float)
        # before the model sees it, so this cannot change a score -- and the end-to-end score
        # comparison in deploy/test_service.py checks that rather than taking it on trust.
        pd.testing.assert_frame_equal(left, right[left.columns], check_dtype=False)
        differing = [c for c in left.columns if left[c].dtype != right[c].dtype]
        print(f"verified: {len(sample)} customers rebuilt from the database match the pack "
              f"on every value", flush=True)
        if differing:
            print(f"  dtype differs on {len(differing)} column(s) (cast to float downstream): "
                  f"{', '.join(differing)}", flush=True)

    rows.to_parquet(os.path.join(a.out, "rows.parquet"), index=False)
    np.savez_compressed(os.path.join(a.out, "events.npz"),
                        customer_ids=store.customer_ids, offsets=store.offsets,
                        day=store.day, numeric=store.numeric, categorical=store.categorical)
    with open(os.path.join(a.out, "vocab.json"), "w") as f:
        json.dump({k: list(map(str, v)) for k, v in store.vocab.items()}, f, indent=1)

    files = ["rows.parquet", "events.npz", "vocab.json"]
    meta = {
        "snapshot": str(SNAPSHOT.date()),
        "n_customers": int(len(rows)),
        "n_events": int(len(store.day)),
        "n_no_history": int(len(set(rows.customer_id) - set(store.customer_ids))),
        "extra": extra,
        "duration_fix": duration_fix,
        "built_from_bundle": os.path.basename(os.path.abspath(a.bundle)),
        "sha256": {f: sha256(os.path.join(a.out, f)) for f in files},
        "bytes": {f: os.path.getsize(os.path.join(a.out, f)) for f in files},
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(meta, f, indent=1)
    total = sum(meta["bytes"].values())
    for f in files:
        print(f"  {f:16s} {meta['bytes'][f] / 1e6:8.1f} MB")
    print(f"  {'TOTAL':16s} {total / 1e6:8.1f} MB   ({meta['n_no_history']:,} customers with no history)")


if __name__ == "__main__":
    sys.exit(main())
