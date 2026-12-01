"""Placebo: stessi trade, direzione (long/short) scelta a caso.

Se una strategia guadagna perche' sa da che parte va il mercato, invertire a caso la direzione dei suoi trade deve
peggiorare il risultato quasi sempre. Se la versione a caso fa spesso uguale o meglio, la direzione non conta:
l'utile viene da altro (trend generale, funding, fortuna).
"""
from __future__ import annotations

import numpy as np


def prova_placebo(rendimenti_lordi_long: np.ndarray, direzioni: np.ndarray, costo_per_trade: float = 0.0,
                  n: int = 5000, seed: int = 0) -> dict:
    """rendimenti_lordi_long: rendimento di ogni trade SE fosse stato long (prezzo uscita/ingresso - 1), senza costi.
    direzioni: +1 long, -1 short, come scelto dalla strategia.
    costo_per_trade: costi totali (fee + slippage, andata e ritorno) come frazione, uguali per vero e placebo.
    Restituisce la somma dei rendimenti netti veri, la distribuzione placebo e il p-value (quota placebo >= vero).
    """
    r = np.asarray(rendimenti_lordi_long, float)
    d = np.asarray(direzioni, float)
    if r.shape != d.shape or r.ndim != 1 or len(r) == 0:
        raise ValueError("rendimenti e direzioni devono essere vettori della stessa lunghezza, non vuoti")
    if not np.all(np.isin(d, (-1, 1))):
        raise ValueError("le direzioni devono essere +1 o -1")
    vero = float(np.sum(d * r - costo_per_trade))
    rng = np.random.default_rng(seed)
    segni = rng.choice((-1.0, 1.0), size=(n, len(r)))
    placebo = (segni * r - costo_per_trade).sum(axis=1)
    return {"vero": vero, "placebo_mediano": float(np.median(placebo)),
            "p_value": float((np.sum(placebo >= vero) + 1) / (n + 1))}
