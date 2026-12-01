"""Prova "dati del futuro" (look-ahead) per una funzione di segnali.

Idea: due serie identiche fino alla candela K e completamente diverse dopo. Un segnale calcolato in modo onesto
fino a K non puo' cambiare: se cambia, la funzione ha guardato candele successive (es. shift(-1), rolling centrati,
normalizzazioni su tutta la serie, fit su tutti i dati).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def prova_futuro(segnali: Callable[[pd.DataFrame], pd.Series], df: pd.DataFrame, k: int, seed: int = 7) -> dict:
    """segnali(df) -> Series (o array) lunga quanto df. k: ultima candela uguale nelle due serie.
    Restituisce le posizioni <= k in cui i segnali differiscono (vuoto = nessun dato del futuro rilevato)."""
    if not 0 < k < len(df) - 1:
        raise ValueError("k deve stare dentro la serie, con almeno una candela dopo")
    rng = np.random.default_rng(seed)
    altro = df.copy()
    n_dopo = len(df) - k - 1
    base = float(df["close"].iloc[k])
    passi = np.exp(np.cumsum(rng.normal(0.0, 0.05, n_dopo)))   # una storia diversa dopo k
    nuovo = base * passi
    for col in ("open", "high", "low", "close"):
        if col in altro.columns:
            altro.iloc[k + 1:, altro.columns.get_loc(col)] = nuovo * {"high": 1.01, "low": 0.99}.get(col, 1.0)
    a = pd.Series(np.asarray(segnali(df)), index=range(len(df)))
    b = pd.Series(np.asarray(segnali(altro)), index=range(len(df)))
    if len(a) != len(df) or len(b) != len(df):
        raise ValueError("segnali() deve restituire un valore per ogni candela")
    prima_a, prima_b = a.iloc[: k + 1], b.iloc[: k + 1]
    diverse = [int(i) for i in prima_a.index if not _uguali(prima_a[i], prima_b[i])]
    return {"k": k, "posizioni_diverse": diverse, "pulito": not diverse}


def _uguali(x, y) -> bool:
    if isinstance(x, float) or isinstance(y, float):
        if pd.isna(x) and pd.isna(y):
            return True
        return bool(np.isclose(x, y, rtol=1e-9, atol=1e-12))
    return x == y
