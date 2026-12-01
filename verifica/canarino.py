"""Canarino: la stessa strategia su prezzi rimescolati.

Le candele vere vengono messe in ordine casuale e riattaccate una dopo l'altra. Restano uguali la volatilita' e la
forma delle singole candele, sparisce ogni informazione nell'ordine. Una strategia che "guadagna" anche qui non sta
leggendo il mercato: sta misurando un errore (costi dimenticati, dati del futuro, troppi parametri).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

REQUIRED = ("open", "high", "low", "close")


def prezzi_rimescolati(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Copia di df con le candele in ordine casuale. Colonne richieste: open, high, low, close (prezzi > 0)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti: {missing}")
    o = df["open"].to_numpy(float)
    if len(o) < 2 or not np.all(o > 0):
        raise ValueError("Servono almeno 2 candele con prezzi positivi.")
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


def prova_canarino(misura: Callable[[pd.DataFrame], float], df: pd.DataFrame, n: int = 20, seed: int = 42) -> dict:
    """Esegue misura(df) sui prezzi veri e su n versioni rimescolate.

    misura: funzione che prende le candele e restituisce un numero (es. profit factor netto della strategia).
    Restituisce il valore vero, i valori del canarino e la quota di canarini che fanno almeno quanto il vero.
    Una quota alta (es. > 0,05) vuol dire: il risultato vero non si distingue dal caso.
    """
    if n < 1:
        raise ValueError("n deve essere almeno 1")
    rng = np.random.default_rng(seed)
    vero = float(misura(df))
    finti = [float(misura(prezzi_rimescolati(df, rng))) for _ in range(n)]
    quota = float(np.mean([f >= vero for f in finti]))
    return {"vero": vero, "canarino": finti, "canarino_mediano": float(np.median(finti)),
            "quota_canarino_almeno_vero": quota}
