"""What-if scoring: score a customer with some profile values changed.

    from app.pack import load                       # deploy/ on PYTHONPATH
    from shopsphere_dl.whatif import WhatIf

    rows, store, _ = load("feature_pack")
    w = WhatIf("models/e8_v1", rows, store)
    w.score(33281, [{"loyalty_score": 0.5}, {"email_opt_in": 0}])

What a what-if score means: the model's probability of a purchase between 1 and 30 Oct 2024 if this
customer's record on 30 Sep 2024 had read this way. It says how the model would react, not what
would happen if the business made the change.

The customer's events (the sequence the GRU reads) stay as they really were. 24 of the 51 features
summarise those same events, so changing one of them moves only the profile half of the input; the
result then carries a warning.

Two modes:
  scenario  single values and combinations are checked: the row must be one a customer could have.
  explain   single values only. SHAP mixes values from different customers, so its rows are not
            possible customers; the result says real_scenario = False.

Every score comes from `predict.score`, the function behind the service and the evaluation.
"""
from __future__ import annotations

import numbers

import numpy as np
import pandas as pd

from . import predict
from .contract import REGION, check_combinations, check_values, load_contract, names

MAX_VARIANTS = 1000
FIXED_INPUTS = {"customer_id": "it identifies the customer",
                "cutoff": "every score is as at the 30 Sep 2024 snapshot the model was trained on",
                "snapshot_month": "every score is as at the 30 Sep 2024 snapshot the model was trained on"}


class WhatIfError(ValueError):
    """A what-if request that must not be scored. The message says why."""


class UnknownCustomer(WhatIfError):
    """The id is not a customer in the feature pack."""


def check_customer(customer_id, rows: pd.DataFrame) -> int:
    """Return the id if it is a real customer in the pack; refuse it otherwise.

    An invented id must never reach `predict.score`. The event store looks events up by customer
    id, so an unknown id gets an empty history and a plausible, wrong score with no error.
    """
    if isinstance(customer_id, bool) or not pd.api.types.is_integer(customer_id):
        raise UnknownCustomer(f"customer_id must be a whole number, got {customer_id!r}")
    if not (rows.customer_id == customer_id).any():
        raise UnknownCustomer(f"customer {customer_id} is not in the feature pack, so it has no event "
                              f"history to score with")
    return int(customer_id)


class WhatIf:
    def __init__(self, bundle: str, rows: pd.DataFrame, store, models: list[dict] | None = None,
                 model_version: str = "e8_v1"):
        self.bundle, self.rows, self.store = bundle, rows, store
        self.models = models if models is not None else predict.load_models(bundle, store.vocab)
        self.contract = load_contract(model_version)
        self.features = names(self.contract)
        prep = self.models[0]["prep"]
        if self.features != prep._num + prep._cat:
            raise RuntimeError(f"feature contract {model_version} does not list this bundle's features")
        problems = check_values(rows, self.contract)          # a different pack would have other ranges
        if problems or len(rows) != self.contract["customers"]:
            raise RuntimeError(f"feature contract {model_version} was not made from this feature pack: "
                               f"{problems[:1] or len(rows)}")
        self.about_events = {f["name"] for f in self.contract["features"] if f["source"] == "events"}
        self.categories = {f["name"]: f["categories"] for f in self.contract["features"] if f["type"] == "category"}
        self.regions = set(rows[REGION].itertuples(index=False, name=None))

    # ------------------------------------------------------------------ scoring

    def _base(self, customer_id: int) -> pd.DataFrame:
        return self.rows[self.rows.customer_id == customer_id]

    def values(self, customer_id: int) -> dict:
        """The customer's current value of every feature, in the contract's order; None = blank.

        The starting point for a what-if. `score` accepts any of these values back unchanged.
        """
        row = self._base(check_customer(customer_id, self.rows)).iloc[0]
        kinds = {"category": str, "integer": int, "number": float}
        return {f["name"]: None if pd.isna(row[f["name"]]) else kinds[f["type"]](row[f["name"]])
                for f in self.contract["features"]}

    def _score_rows(self, customer_id: int, v: pd.DataFrame) -> np.ndarray:
        """Score full rows of one customer: the id goes in once, the variants go in as rows."""
        out = predict.score(self.bundle, None, [customer_id], rows=v, store=self.store,
                            models=self.models, verbose=False)
        assert len(out) == len(v)
        return out.score.to_numpy()

    def score(self, customer_id: int, changes: list[dict], mode: str = "scenario") -> dict:
        """Score one customer once per entry of `changes`; {} is the customer unchanged.

        Each entry maps feature names to new values; None means blank (unknown). Features left out
        keep the customer's real value. Raises WhatIfError, naming the variant, if any is refused.
        """
        if mode not in ("scenario", "explain"):
            raise WhatIfError(f"mode must be scenario or explain, got {mode!r}")
        cid = check_customer(customer_id, self.rows)
        if not 1 <= len(changes) <= MAX_VARIANTS:
            raise WhatIfError(f"send between 1 and {MAX_VARIANTS} variants, got {len(changes)}")
        for i, change in enumerate(changes):
            for name, value in change.items():
                if name in FIXED_INPUTS:
                    raise WhatIfError(f"variant {i}: {name} cannot be changed: {FIXED_INPUTS[name]}")
                if name not in self.features:
                    raise WhatIfError(f"variant {i}: unknown feature {name!r}")
                if not (value is None or isinstance(value, (str, numbers.Real))):
                    raise WhatIfError(f"variant {i}: {name}={value!r} is not a single value")

        base = self._base(cid)
        v = base.loc[base.index.repeat(len(changes) + 1)].reset_index(drop=True)      # row 0 = unchanged
        for name in {n for c in changes for n in c}:
            column = v[name].astype(object)
            for i, change in enumerate(changes, start=1):
                if name in change:
                    column[i] = np.nan if change[name] is None else change[name]
            v[name] = column
        self._refuse(v, changes, mode)
        for name in self.features:                                                    # checked: safe to cast
            if name not in self.categories:
                v[name] = v[name].astype(float)

        s = self._score_rows(cid, v)
        moved = sorted({n for c in changes for n in c} & self.about_events)
        warnings = [f"{', '.join(moved)}: these summarise the customer's sessions and orders, which the "
                    f"model also reads directly and which were not changed, so the effect is only partly "
                    f"shown"] if moved else []
        return {"model_version": self.contract["model_version"], "snapshot": self.contract["snapshot"],
                "customer_id": cid, "mode": mode, "real_scenario": mode == "scenario",
                "events": "unchanged", "baseline_score": float(s[0]),
                "variants": [{"changes": c, "score": float(x), "difference": float(x - s[0])}
                             for c, x in zip(changes, s[1:])],
                "warnings": warnings}

    def _refuse(self, v: pd.DataFrame, changes: list[dict], mode: str) -> None:
        """Raise for the first variant with a problem."""
        def problems(rows):
            found = check_values(rows, self.contract)
            if not found and mode == "scenario":
                numeric = {n: float for n in self.features if n not in self.categories}
                broken = check_combinations(rows.astype(numeric), self.regions)
                found = ["no real customer looks like this; broken rules: " + "; ".join(broken)] if broken else []
            return found

        if not problems(v):
            return
        good, bad = 0, len(changes)                          # rows up to `good` are fine, up to `bad` are not
        while bad - good > 1:                                # halve the gap: a few checks, not one per variant
            mid = (good + bad) // 2
            good, bad = (good, mid) if problems(v.iloc[:mid + 1]) else (mid, bad)
        raise WhatIfError(f"variant {bad - 1}: " + "; ".join(problems(v.iloc[[bad]])))

    # ------------------------------------------------------------------ for SHAP and similar tools

    def matrix(self, customer_ids) -> pd.DataFrame:
        """The customers' 51 features as numbers, in the model's order, one row per id given.

        Categories become their position in the contract's list (0, 1, 2, ...); blanks stay NaN.
        """
        ids = [check_customer(c, self.rows) for c in customer_ids]
        x = self.rows.set_index("customer_id").loc[ids, self.features].copy()
        for name, cats in self.categories.items():
            x[name] = x[name].map({c: i for i, c in enumerate(cats)})
        return x.astype(float)

    def predict_fn(self, customer_id: int):
        """A function matrix -> scores for one customer, as SHAP's KernelExplainer expects.

        Works in explain mode, with this customer's real events in every row. Takes any number of
        rows and scores them MAX_VARIANTS at a time.
        """
        cid = check_customer(customer_id, self.rows)
        base = self._base(cid)

        def f(x) -> np.ndarray:
            x = pd.DataFrame(np.asarray(x, dtype=float), columns=self.features)
            for name, cats in self.categories.items():
                bad = ~x[name].isin(range(len(cats)))
                if bad.any():
                    raise WhatIfError(f"{name}={x[name][bad].iloc[0]} is not a category position (0 to {len(cats) - 1})")
                x[name] = np.array(cats, dtype=object)[x[name].astype(int)]
            problems = check_values(x, self.contract)
            if problems:
                raise WhatIfError("; ".join(problems))
            x["customer_id"], x["cutoff"] = cid, base.cutoff.iloc[0]
            x["snapshot_month"] = base.snapshot_month.iloc[0]
            return np.concatenate([self._score_rows(cid, x.iloc[i:i + MAX_VARIANTS])
                                   for i in range(0, len(x), MAX_VARIANTS)])
        return f
