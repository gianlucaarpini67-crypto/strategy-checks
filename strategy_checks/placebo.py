"""Placebo: same trades, direction (long/short) chosen at random.

If a strategy makes money because it knows where the market is going, randomly flipping the direction of its trades
must make the result worse almost every time. If the random version often does as well or better, the direction
does not matter: the profit comes from something else (overall trend, funding, luck).
"""
from __future__ import annotations

import numpy as np


def placebo_test(long_gross_returns: np.ndarray, directions: np.ndarray, cost_per_trade: float = 0.0,
                 n: int = 5000, seed: int = 0) -> dict:
    """long_gross_returns: return of each trade IF it had been long (exit/entry price - 1), without costs.
    directions: +1 long, -1 short, as chosen by the strategy.
    cost_per_trade: total costs (fees + slippage, round trip) as a fraction, the same for real and placebo.
    Returns the sum of real net returns, the placebo median and the p-value (share of placebo >= real).
    """
    r = np.asarray(long_gross_returns, float)
    d = np.asarray(directions, float)
    if r.shape != d.shape or r.ndim != 1 or len(r) == 0:
        raise ValueError("returns and directions must be non-empty vectors of the same length")
    if not np.all(np.isin(d, (-1, 1))):
        raise ValueError("directions must be +1 or -1")
    real = float(np.sum(d * r - cost_per_trade))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n, len(r)))
    placebo = (signs * r - cost_per_trade).sum(axis=1)
    return {"real": real, "placebo_median": float(np.median(placebo)),
            "p_value": float((np.sum(placebo >= real) + 1) / (n + 1))}
