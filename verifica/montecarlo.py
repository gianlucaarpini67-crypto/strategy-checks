"""Monte Carlo sull'ordine dei trade.

Il drawdown di un backtest dipende dall'ordine in cui sono capitati i trade. Rimescolando l'ordine migliaia di
volte si vede quanto sarebbe potuto andare peggio con gli STESSI trade: il drawdown "di progetto" e' il 95esimo
percentile, non quello capitato una volta.
"""
from __future__ import annotations

import numpy as np


def max_drawdown(rendimenti: np.ndarray) -> float:
    """Massima perdita dal picco (0,25 = -25%) della curva composta dai rendimenti per trade."""
    eq = np.cumprod(1.0 + np.asarray(rendimenti, float))
    eq = np.concatenate([[1.0], eq])
    return float(np.max(1.0 - eq / np.maximum.accumulate(eq)))


def montecarlo_ordine(rendimenti: np.ndarray, n: int = 5000, seed: int = 0, ricampiona: bool = False) -> dict:
    """rendimenti: rendimento netto di ogni trade come frazione del capitale (es. 0,01 = +1%).
    ricampiona=False rimescola l'ordine (stessi trade); True estrae con reinserimento (bootstrap: anche quali trade).
    """
    r = np.asarray(rendimenti, float)
    if r.ndim != 1 or len(r) < 2:
        raise ValueError("servono almeno 2 trade")
    if np.any(r <= -1.0):
        raise ValueError("un trade non puo' perdere il 100% o piu' del capitale")
    rng = np.random.default_rng(seed)
    dd, fin = np.empty(n), np.empty(n)
    for k in range(n):
        x = rng.choice(r, size=len(r), replace=True) if ricampiona else rng.permutation(r)
        dd[k] = max_drawdown(x)
        fin[k] = np.prod(1.0 + x) - 1.0
    return {"drawdown_storico": max_drawdown(r), "drawdown_mediano": float(np.median(dd)),
            "drawdown_p95": float(np.percentile(dd, 95)), "drawdown_p99": float(np.percentile(dd, 99)),
            "rendimento_p05": float(np.percentile(fin, 5)), "quota_in_perdita": float(np.mean(fin < 0))}
