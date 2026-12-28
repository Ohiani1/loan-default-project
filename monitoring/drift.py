"""How far live data has moved from the training data.

PSI (population stability index) splits a feature into bins and adds up how much the
share of loans in each bin has changed. 0 is no change; above 0.2 is usually called large.

Numeric bins are the deciles of the training data. Equal-width bins, which Evidently
uses for its own PSI, put nearly every income into one bin because of a few huge ones:
they miss a 40% drop in everyone's income. tests/test_monitoring.py shows it.
"""

import numpy as np
import pandas as pd

EMPTY = 1e-4  # stands in for an empty bin's share, which would make the logarithm infinite


def bin_shares(reference: pd.Series, current: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    if pd.api.types.is_numeric_dtype(reference):
        edges = np.unique(np.quantile(reference, np.linspace(0.1, 0.9, 9)))

        def count(s):
            # The outer bins are open, so values beyond the training range are counted too.
            return np.bincount(np.searchsorted(edges, s, side="right"), minlength=len(edges) + 1)
    else:
        values = sorted(set(reference) | set(current))

        def count(s):
            return s.value_counts().reindex(values, fill_value=0).to_numpy()

    return count(reference) / len(reference), count(current) / len(current)


def psi(reference: pd.Series, current: pd.Series) -> float:
    a, b = (np.clip(s, EMPTY, None) for s in bin_shares(reference, current))
    return float(((b - a) * np.log(b / a)).sum())


def outside_training(reference: pd.Series, current: pd.Series) -> float:
    """Share of values beyond the training range, or in a category it doesn't have."""
    if pd.api.types.is_numeric_dtype(reference):
        seen = current.between(reference.min(), reference.max())
    else:
        seen = current.isin(reference.unique())
    return float(1 - seen.mean())


def typical(s: pd.Series) -> str:
    """The median, or the most common value, to say in words what moved."""
    if pd.api.types.is_numeric_dtype(s):
        return f"median {s.median():,.4g}" if s.median() < 1000 else f"median {s.median():,.0f}"
    top = s.value_counts(normalize=True)
    return f"{top.index[0]} {top.iloc[0]:.0%}"
