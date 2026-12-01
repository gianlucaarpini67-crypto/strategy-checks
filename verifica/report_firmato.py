"""Report firmato: i numeri restano legati ai file che li hanno prodotti.

Il report contiene l'impronta SHA-256 di ogni file usato (dati, script, configurazione) e dei risultati.
Chi lo riceve puo' ricalcolare le impronte: se un dato, uno script o un numero e' stato cambiato a mano, la
verifica fallisce. Serve contro i "certificati" scritti a mano che non corrispondono ai trade veri.

Uso da riga di comando:
    python -m verifica.report_firmato crea risultati.json report.json dati.parquet script.py config.json
    python -m verifica.report_firmato verifica report.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def impronta(percorso: str | Path) -> str:
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()


def crea(risultati: str, uscita: str, sorgenti: list[str]) -> dict:
    dati = json.loads(Path(risultati).read_text(encoding="utf-8"))
    rep = {"creato_utc": datetime.now(timezone.utc).isoformat(),
           "risultati_file": str(risultati), "risultati_sha256": impronta(risultati), "risultati": dati,
           "sorgenti": {str(p): impronta(p) for p in sorgenti}}
    Path(uscita).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def verifica(report: str) -> list[str]:
    """Restituisce l'elenco dei problemi; lista vuota = tutto coincide."""
    rep = json.loads(Path(report).read_text(encoding="utf-8"))
    problemi = []
    voci = dict(rep["sorgenti"])
    voci[rep["risultati_file"]] = rep["risultati_sha256"]
    for p, atteso in voci.items():
        if not Path(p).exists():
            problemi.append(f"manca il file: {p}")
        elif impronta(p) != atteso:
            problemi.append(f"file cambiato: {p}")
    if Path(rep["risultati_file"]).exists():
        attuali = json.loads(Path(rep["risultati_file"]).read_text(encoding="utf-8"))
        if attuali != rep["risultati"]:
            problemi.append("i numeri nel report non coincidono con il file dei risultati")
    return problemi


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "crea":
        crea(sys.argv[2], sys.argv[3], sys.argv[4:])
        print("report creato:", sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "verifica":
        p = verifica(sys.argv[2])
        print("OK: tutto coincide" if not p else "\n".join(["NON VALIDO:"] + p))
        sys.exit(0 if not p else 1)
    else:
        print(__doc__)
        sys.exit(2)
