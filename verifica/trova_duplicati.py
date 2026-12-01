"""Trova i moduli Python duplicati e dice quale copia viene importata davvero.

Problema visto piu' volte: due file con lo stesso nome in cartelle diverse; l'agente AI corregge una copia, Python
importa l'altra, e il bug "corretto" resta. Questo strumento elenca i nomi di file .py presenti piu' volte e, per
ogni modulo chiesto, il percorso che Python caricherebbe partendo dalla cartella indicata.

Uso: python -m verifica.trova_duplicati <cartella_progetto> [modulo.da.controllare ...]
"""
from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

ESCLUSE = {".venv", "venv", "__pycache__", ".git", "site-packages", "node_modules"}


def duplicati(cartella: str | Path) -> dict[str, list[str]]:
    """{nome_file.py: [percorsi]} solo per i nomi presenti in piu' di un posto (esclusi venv, cache, .git)."""
    trovati = defaultdict(list)
    for p in Path(cartella).rglob("*.py"):
        if ESCLUSE.intersection(p.parts) or p.name == "__init__.py":
            continue
        trovati[p.name].append(str(p))
    return {k: sorted(v) for k, v in sorted(trovati.items()) if len(v) > 1}


def copia_importata(cartella: str | Path, modulo: str) -> str | None:
    """Percorso del file che 'import modulo' caricherebbe con la cartella in testa al percorso di ricerca."""
    vecchio = list(sys.path)
    sys.path.insert(0, str(Path(cartella).resolve()))
    try:
        spec = importlib.util.find_spec(modulo)
    except (ImportError, ValueError):
        spec = None
    finally:
        sys.path[:] = vecchio
    return spec.origin if spec is not None else None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = sys.argv[1]
    d = duplicati(root)
    print(f"Nomi duplicati: {len(d)}")
    for nome, percorsi in d.items():
        print(f"  {nome}")
        for p in percorsi:
            print(f"     {p}")
    for m in sys.argv[2:]:
        print(f"import {m} -> {copia_importata(root, m)}")
