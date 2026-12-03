"""Load the frozen feature pack, so the service never opens the database.

`deploy/build_feature_pack.py` writes the pack; this reads it back into exactly the two objects
`shopsphere_dl.predict.score` wants: the static feature rows and an `EventStore`. The arrays are
the ones the store produced at build time, so nothing is recomputed or re-encoded here.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from shopsphere_dl.sequences import EventStore

FILES = ("rows.parquet", "events.npz", "vocab.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(pack_dir: str, verify: bool = True) -> tuple[pd.DataFrame, EventStore, dict]:
    """Return (rows, store, manifest).

    `verify` re-hashes every file against the manifest. It costs about a second and it is the
    difference between "the service is serving the model we tested" and "the service is serving
    whatever happened to be in the image", so it stays on by default.
    """
    with open(os.path.join(pack_dir, "manifest.json")) as f:
        manifest = json.load(f)
    if verify:
        for name in FILES:
            got = _sha256(os.path.join(pack_dir, name))
            want = manifest["sha256"][name]
            if got != want:
                raise RuntimeError(f"feature pack file {name} does not match its manifest "
                                   f"(sha256 {got[:12]}… != {want[:12]}…)")
    rows = pd.read_parquet(os.path.join(pack_dir, "rows.parquet"))
    with np.load(os.path.join(pack_dir, "events.npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in ("customer_ids", "offsets", "day", "numeric", "categorical")}
    with open(os.path.join(pack_dir, "vocab.json")) as f:
        vocab = json.load(f)
    store = EventStore(customer_ids=arrays["customer_ids"], offsets=arrays["offsets"],
                       day=arrays["day"], numeric=arrays["numeric"],
                       categorical=arrays["categorical"], vocab=vocab)
    return rows, store, manifest
