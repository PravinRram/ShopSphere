"""Two mistakes that used to give wrong scores without an error (found 24 Dec 2026).

1. ids=[c, c, c, c] with four variant rows of c returned 16 rows, not 4.
2. Variant rows given invented ids were scored as customers with no history.

No bundle or database needed.
"""
import json

import numpy as np
import pandas as pd
import pytest

from shopsphere_dl import predict
from shopsphere_dl.sequences import CATEGORICAL, EventStore, numeric_columns
from shopsphere_dl.whatif import UnknownCustomer, check_customer


@pytest.fixture
def tiny(tmp_path):
    """A bundle manifest and an event store, just enough to reach the check."""
    vocab = {c: ["a"] for c in CATEGORICAL}
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"settings": {"duration_fix": True, "n_events": 4}, "event_vocab": vocab}))
    store = EventStore(np.array([1, 2]), np.array([0, 1, 2]), np.zeros(2, np.int32),
                       np.zeros((2, len(numeric_columns(True))), np.float32),
                       np.zeros((2, len(CATEGORICAL)), np.int64), vocab)
    return str(tmp_path), store


def test_repeated_ids_with_variant_rows_are_refused(tiny):
    bundle, store = tiny
    rows = pd.DataFrame({"customer_id": [1, 1, 1, 1, 2]})
    with pytest.raises(ValueError, match="customer 1 is repeated in ids and also has several rows"):
        predict.score(bundle, None, [1, 1, 1, 1], rows=rows, store=store, models=[], verbose=False)
    with pytest.raises(ValueError, match="customer 1 is repeated"):          # mixed with a clean id
        predict.score(bundle, None, [2, 1, 1], rows=rows, store=store, models=[], verbose=False)


def test_invented_and_malformed_ids_are_refused():
    rows = pd.DataFrame({"customer_id": [1, 2]})
    assert check_customer(np.int64(2), rows) == 2
    for bad in (900001, -1, "1", 1.0, True, None):
        with pytest.raises(UnknownCustomer):
            check_customer(bad, rows)
