"""Recursive test: does the value at time T change with how much history is passed in?

A live bot usually receives the last N candles; a backtest often passes the whole history. Indicators with long
memory (exponential averages, RSI, Wilder ATR) or models trained on the data they receive (HMM, regressions) can
give different values. If the two values at time T differ, the backtest is measuring a different bot.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd


def recursive_test(last_value: Callable[[pd.DataFrame], object], df: pd.DataFrame, window: int,
                   times: Iterable[int], rel_tolerance: float = 1e-6) -> dict:
    """last_value(candles) -> value at the last candle (a number or a label, e.g. 'BUY' / None).
    window: candles the live bot receives. times: positions T to check (T + 1 >= window).
    """
    rows = []
    for t in times:
        if t + 1 < window or t >= len(df):
            raise ValueError(f"time {t} out of range for window {window}")
        full = last_value(df.iloc[: t + 1])
        windowed = last_value(df.iloc[t + 1 - window: t + 1])
        rows.append({"t": int(t), "full_history": full, "window": windowed,
                     "equal": _equal(full, windowed, rel_tolerance)})
    r = pd.DataFrame(rows)
    return {"times": len(r), "different": int((~r["equal"]).sum()), "share_different": float((~r["equal"]).mean()),
            "detail": r}


def _equal(x, y, tol) -> bool:
    if x is None or y is None:
        return x is y
    if isinstance(x, (int, float, np.floating)) and isinstance(y, (int, float, np.floating)):
        if np.isnan(x) and np.isnan(y):
            return True
        return bool(abs(x - y) <= tol * max(1.0, abs(x), abs(y)))
    return x == y
