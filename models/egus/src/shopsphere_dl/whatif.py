"""What-if scoring: score a customer with some profile values changed."""
from __future__ import annotations

import pandas as pd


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
