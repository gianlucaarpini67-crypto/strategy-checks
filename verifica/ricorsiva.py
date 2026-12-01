"""Prova "ricorsiva": il valore all'istante T cambia secondo quanta storia si passa?

Dal vivo un bot riceve di solito le ultime N candele; un backtest spesso passa tutta la storia. Indicatori con
memoria lunga (medie esponenziali, RSI, ATR di Wilder) o modelli addestrati sui dati ricevuti (HMM, regressioni)
possono dare valori diversi. Se all'istante T i due valori non coincidono, il backtest misura un bot diverso.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd


def prova_ricorsiva(valore_finale: Callable[[pd.DataFrame], object], df: pd.DataFrame, finestra: int,
                    istanti: Iterable[int], tolleranza_rel: float = 1e-6) -> dict:
    """valore_finale(candele) -> valore all'ultima candela (numero o etichetta, es. 'BUY' / None).
    finestra: candele che riceve il bot dal vivo. istanti: posizioni T da controllare (T + 1 >= finestra).
    """
    righe = []
    for t in istanti:
        if t + 1 < finestra or t >= len(df):
            raise ValueError(f"istante {t} fuori dai limiti per finestra {finestra}")
        tutto = valore_finale(df.iloc[: t + 1])
        ultime = valore_finale(df.iloc[t + 1 - finestra: t + 1])
        righe.append({"t": int(t), "storia_completa": tutto, "finestra": ultime,
                      "uguale": _uguali(tutto, ultime, tolleranza_rel)})
    r = pd.DataFrame(righe)
    return {"istanti": len(r), "diversi": int((~r["uguale"]).sum()), "quota_diversi": float((~r["uguale"]).mean()),
            "dettaglio": r}


def _uguali(x, y, tol) -> bool:
    if x is None or y is None:
        return x is y
    if isinstance(x, (int, float, np.floating)) and isinstance(y, (int, float, np.floating)):
        if np.isnan(x) and np.isnan(y):
            return True
        return bool(abs(x - y) <= tol * max(1.0, abs(x), abs(y)))
    return x == y
