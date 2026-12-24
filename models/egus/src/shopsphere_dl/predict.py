"""Score customers with an exported model bundle (see export.py).

    python -m shopsphere_dl.predict --bundle models/e4t_v1 --who test --out submission_E4T.csv
    python -m shopsphere_dl.predict --bundle models/e4t_v1 --who all  --out scores_all.csv   # dashboard

Every customer is scored as at the 30 Sep 2024 snapshot: the same features (`build`) and event
windows (`EventStore`) the models were trained on, under the same cutoff rules. Each of the 25
models gives sigmoid(logit / temperature); the score is their mean, the probability of at least
one purchase between 1 and 30 Oct 2024.

Output columns: customer_id, score (probability), rank (1 = most likely to buy).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import time

import numpy as np
import pandas as pd
import torch

from .cutoff_rules import SNAPSHOT, load_tables
from .dataset import SnapshotRows
from .export import build_model
from .features_extra import add_extra, load_extra
from .features_static import build
from .sequences import CATEGORICAL as SEQ_CATEGORICAL, EventStore, numeric_columns


def customer_ids(db: str, who: str) -> np.ndarray:
    con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    q = {"test": "SELECT customer_id FROM test", "train": "SELECT customer_id FROM train",
         "all": "SELECT customer_id FROM customers"}[who]
    ids = pd.read_sql_query(q, con).customer_id.to_numpy()
    con.close()
    return ids


def load_models(bundle: str, vocab: dict, max_models: int | None = None) -> list[dict]:
    """Load and build every model in the bundle once, ready to score.

    `score` loads the 25 checkpoints on every call. That is right for a one-off batch job and
    wrong for a service: those `torch.load` calls are almost the entire cost of scoring a single
    customer. The deployed service calls this at startup and hands the result to
    `score(models=...)`, so the scoring loop below stays the only implementation of scoring.
    """
    device = torch.device("cpu")
    with open(os.path.join(bundle, "manifest.json")) as f:
        manifest = json.load(f)
    paths = sorted(glob.glob(os.path.join(bundle, "model_s*_f*.pt")))
    if max_models:
        paths = paths[:max_models]
    loaded = []
    for path in paths:
        m = torch.load(path, map_location=device, weights_only=False)
        net = build_model(m["prep"], vocab, manifest["settings"])
        net.load_state_dict(m["state_dict"])
        net.eval()
        loaded.append({"prep": m["prep"], "temperature": m["temperature"], "net": net,
                       "name": os.path.basename(path)})
    return loaded


def score(bundle: str, db: str, ids, tables=None, store=None, verbose=True, max_models=None,
          batch_size=8192, rows=None, models=None) -> pd.DataFrame:
    """Mean calibrated probability over the bundle's models (all 25, or the first `max_models`).

    `rows` and `models` let a long-running service skip the two expensive setup steps: pass the
    static feature rows from a prebuilt feature pack instead of reading the database, and the
    models from `load_models` instead of reloading them per call. The scoring loop is identical
    either way, so a deployed score is the same number as a score from the command line.

    To score variants of a customer, pass their id once in `ids` and several rows with that id in
    `rows`: one score comes back per row, in the order of `rows` within each customer. Repeating
    the id as well is refused. The ids must be real customers: the event store holds events by
    customer id, so an invented id is scored as a customer with no history. This function cannot
    tell the two apart (6,455 real customers have no events); whatif.check_customer can.
    """
    with open(os.path.join(bundle, "manifest.json")) as f:
        manifest = json.load(f)
    duration_fix = manifest["settings"].get("duration_fix", False)    # audit A4: E8 onwards; absent before
    t0 = time.time()
    if rows is None:
        tables = tables if tables is not None else load_tables(db)
        store = store if store is not None else EventStore.from_tables(tables, duration_fix=duration_fix)
    assert store is not None, "pass store= when passing rows="
    for c in SEQ_CATEGORICAL:                     # embedding sizes depend on these lists: they must match
        assert list(map(str, store.vocab[c])) == manifest["event_vocab"][c], f"event vocabulary changed: {c}"
    assert store.numeric.shape[1] == len(numeric_columns(duration_fix)), (
        f"the event store has {store.numeric.shape[1]} numbers per event but the bundle expects "
        f"{len(numeric_columns(duration_fix))}: it was built with a different duration_fix setting")
    if rows is None:
        rows = build(tables, SNAPSHOT, ids, duration_fix=duration_fix)
        extra = manifest["settings"].get("extra", "")             # e4t_v1 has none; e7 adds crm,geo
        if extra:
            rows = add_extra(rows, load_extra(db), extra)
    else:                                         # prebuilt pack: take the rows asked for, in order
        indexed = rows.set_index("customer_id")
        absent = [c for c in ids if c not in indexed.index]
        assert not absent, f"{len(absent)} customers are not in the feature pack"
        ids_index = pd.Index(ids)
        several_rows = set(indexed.index[indexed.index.duplicated()])
        clash = [c for c in ids_index[ids_index.duplicated()].unique() if c in several_rows]
        if clash:                                  # .loc would return every row once per repeat: n x n rows
            raise ValueError(f"customer {clash[0]} is repeated in ids and also has several rows: pass each "
                             f"id once and put the variants in rows")
        rows = indexed.loc[list(ids)].reset_index()
    missing = set(ids) - set(rows.customer_id)
    assert not missing, f"{len(missing)} customers have no profile at the snapshot"
    rows["target"] = 0                            # placeholder: SnapshotRows expects the column

    if models is None:
        models = load_models(bundle, store.vocab, max_models)
    # A row's events depend only on its customer and cutoff, not on the model or the profile
    # columns. So each distinct (customer, cutoff) is cut out once, encoded once per model, and
    # reused by every row that shares it. `which` maps each row to its event sequence. Sequences
    # keep their first-seen order, so a batch with no repeats goes through the network in exactly
    # the same slices as it would row by row.
    which = rows.groupby(["customer_id", "cutoff"], sort=False).ngroup().to_numpy(copy=True)
    first = np.unique(which, return_index=True)[1]
    seq = SnapshotRows(rows.iloc[first], models[0]["prep"], store,
                       manifest["settings"]["n_events"]).collate(np.arange(len(first)))
    t_data = time.time() - t0
    probs = []
    t1 = time.time()
    for m in models:
        num, cat = m["prep"].transform(rows)
        logits = []
        with torch.no_grad():
            summary = None
            if m["net"].use_sequence:
                summary = torch.cat([
                    m["net"].encode_events({k: seq[k][i:i + batch_size]
                                            for k in ("seq_num", "seq_cat", "seq_time", "seq_len")})
                    for i in range(0, len(first), batch_size)])
            for i in range(0, len(rows), batch_size):
                sl = slice(i, i + batch_size)
                b = {"static_num": torch.from_numpy(num[sl]), "static_cat": torch.from_numpy(cat[sl])}
                if summary is not None:
                    b["seq_summary"] = summary[torch.from_numpy(which[sl])]
                logits.append(m["net"](b).numpy())
        logits = np.concatenate(logits)
        probs.append(1 / (1 + np.exp(-logits / m["temperature"])))
    t_models = time.time() - t1
    out = pd.DataFrame({"customer_id": rows.customer_id.values, "score": np.mean(probs, axis=0)})
    out["rank"] = out.score.rank(ascending=False, method="first").astype(int)
    if verbose:
        print(f"scored {len(out):,} customers with {len(probs)} models: data {t_data:.0f}s, "
              f"models {t_models:.0f}s, mean score {out.score.mean():.4f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--who", default="test", choices=["test", "train", "all"])
    p.add_argument("--out", required=True)
    p.add_argument("--max-models", type=int, default=None, help="use only the first N models (faster, less stable)")
    p.add_argument("--threshold", type=float, default=None,
                   help="also write <out>_labels.csv with target = 1 where score >= threshold")
    a = p.parse_args()
    db = os.environ.get("SHOPSPHERE_DB", "shopsphere.db")
    out = score(a.bundle, db, customer_ids(db, a.who), max_models=a.max_models)
    out.sort_values("customer_id").to_csv(a.out, index=False)
    if a.threshold is not None:
        lab = out.assign(target=(out.score >= a.threshold).astype(int))[["customer_id", "target"]]
        lab.sort_values("customer_id").to_csv(a.out.replace(".csv", "_labels.csv"), index=False)


if __name__ == "__main__":
    main()
