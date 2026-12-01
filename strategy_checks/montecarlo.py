"""Monte Carlo on the order of trades.

A backtest's drawdown depends on the order in which the trades happened. Shuffling the order thousands of times
shows how much worse it could have gone with the SAME trades: the drawdown to plan for is the 95th percentile,
not the one that happened once.
"""
from __future__ import annotations

import numpy as np


def max_drawdown(returns: np.ndarray) -> float:
    """Largest fall from a peak (0.25 = -25%) of the equity curve compounded from per-trade returns."""
    eq = np.cumprod(1.0 + np.asarray(returns, float))
    eq = np.concatenate([[1.0], eq])
    return float(np.max(1.0 - eq / np.maximum.accumulate(eq)))


def montecarlo_order(returns: np.ndarray, n: int = 5000, seed: int = 0, resample: bool = False) -> dict:
    """returns: net return of each trade as a fraction of capital (e.g. 0.01 = +1%).
    Drawdowns: resample=False shuffles the order (same trades); True draws with replacement (also which trades).
    share_losing and return_p05 always come from resampling: shuffling alone never changes the final result,
    because a product does not depend on the order of its factors.
    """
    r = np.asarray(returns, float)
    if r.ndim != 1 or len(r) < 2:
        raise ValueError("at least 2 trades are required")
    if np.any(r <= -1.0):
        raise ValueError("a trade cannot lose 100% or more of the capital")
    rng = np.random.default_rng(seed)
    dd, final = np.empty(n), np.empty(n)
    for k in range(n):
        boot = rng.choice(r, size=len(r), replace=True)
        dd[k] = max_drawdown(boot if resample else rng.permutation(r))
        final[k] = np.prod(1.0 + boot) - 1.0
    return {"historical_drawdown": max_drawdown(r), "median_drawdown": float(np.median(dd)),
            "drawdown_p95": float(np.percentile(dd, 95)), "drawdown_p99": float(np.percentile(dd, 99)),
            "return_p05": float(np.percentile(final, 5)), "share_losing": float(np.mean(final < 0))}
