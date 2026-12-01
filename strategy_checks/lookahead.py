"""Look-ahead test for a signal function.

Idea: two price series identical up to candle K and completely different afterwards. A signal computed honestly up
to K cannot change: if it does, the function looked at later candles (e.g. shift(-1), centred rolling windows,
normalisation over the whole series, models fitted on all the data).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def lookahead_test(signals: Callable[[pd.DataFrame], pd.Series], df: pd.DataFrame, k: int, seed: int = 7) -> dict:
    """signals(df) -> Series (or array) as long as df. k: last candle that is identical in the two series.
    Returns the positions <= k where the signals differ (empty = no future data detected)."""
    if not 0 < k < len(df) - 1:
        raise ValueError("k must be inside the series, with at least one candle after it")
    rng = np.random.default_rng(seed)
    other = df.copy()
    n_after = len(df) - k - 1
    base = float(df["close"].iloc[k])
    path = base * np.exp(np.cumsum(rng.normal(0.0, 0.05, n_after)))   # a different future after k
    for col in ("open", "high", "low", "close"):
        if col in other.columns:
            other.iloc[k + 1:, other.columns.get_loc(col)] = path * {"high": 1.01, "low": 0.99}.get(col, 1.0)
    a = pd.Series(np.asarray(signals(df)), index=range(len(df)))
    b = pd.Series(np.asarray(signals(other)), index=range(len(df)))
    if len(a) != len(df) or len(b) != len(df):
        raise ValueError("signals() must return one value per candle")
    before_a, before_b = a.iloc[: k + 1], b.iloc[: k + 1]
    different = [int(i) for i in before_a.index if not _equal(before_a[i], before_b[i])]
    return {"k": k, "different_positions": different, "clean": not different}


def _equal(x, y) -> bool:
    if isinstance(x, float) or isinstance(y, float):
        if pd.isna(x) and pd.isna(y):
            return True
        return bool(np.isclose(x, y, rtol=1e-9, atol=1e-12))
    return x == y
