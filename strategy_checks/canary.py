"""Canary: run the same strategy on shuffled prices.

The real candles are put in random order and chained one after the other. Volatility and the shape of each candle
stay the same; any information carried by the ORDER disappears. A strategy that also "makes money" here is not
reading the market: it is measuring a mistake (forgotten costs, future data, too many parameters).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

REQUIRED = ("open", "high", "low", "close")


def shuffled_prices(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Copy of df with candles in random order. Required columns: open, high, low, close (prices > 0)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    o = df["open"].to_numpy(float)
    if len(o) < 2 or not np.all(o > 0):
        raise ValueError("At least 2 candles with positive prices are required.")
    rel = np.stack([df["high"].to_numpy(float) / o, df["low"].to_numpy(float) / o,
                    df["close"].to_numpy(float) / o], axis=1)[rng.permutation(len(o))]
    opens, closes = np.empty(len(o)), np.empty(len(o))
    opens[0] = o[0]
    for i in range(len(o)):
        if i:
            opens[i] = closes[i - 1]
        closes[i] = opens[i] * rel[i, 2]
    out = df.copy()
    out["open"], out["high"], out["low"], out["close"] = opens, opens * rel[:, 0], opens * rel[:, 1], closes
    return out


def canary_test(metric: Callable[[pd.DataFrame], float], df: pd.DataFrame, n: int = 20, seed: int = 42) -> dict:
    """Run metric(df) on the real prices and on n shuffled versions.

    metric: function that takes the candles and returns a number (e.g. the strategy's net profit factor).
    Returns the real value, the canary values and the share of canaries at least as good as the real one.
    A high share (e.g. > 0.05) means: the real result cannot be told apart from chance.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = np.random.default_rng(seed)
    real = float(metric(df))
    fake = [float(metric(shuffled_prices(df, rng))) for _ in range(n)]
    share = float(np.mean([f >= real for f in fake]))
    return {"real": real, "canary": fake, "canary_median": float(np.median(fake)),
            "share_canary_at_least_real": share}
