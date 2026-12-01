"""Ogni strumento ha almeno un caso in cui DEVE dare l'allarme (canarino) e uno in cui non deve."""
import json

import numpy as np
import pandas as pd
import pytest

from verifica.canarino import prezzi_rimescolati, prova_canarino
from verifica.futuro import prova_futuro
from verifica.montecarlo import max_drawdown, montecarlo_ordine
from verifica.placebo import prova_placebo
from verifica.report_firmato import crea, verifica
from verifica.ricorsiva import prova_ricorsiva
from verifica.trova_duplicati import copia_importata, duplicati


def candele(n=600, seed=1, deriva=0.0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(deriva, 0.01, n)))
    o = np.concatenate([[100.0], c[:-1]])
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c})


# ------------------------------------------------------------------ canarino
def test_i_prezzi_rimescolati_conservano_le_candele_ma_non_l_ordine():
    df = candele()
    s = prezzi_rimescolati(df, np.random.default_rng(0))
    ret_vero = np.sort((df.close / df.open).to_numpy())
    ret_finto = np.sort((s.close / s.open).to_numpy())
    assert np.allclose(ret_vero, ret_finto), "Stesse candele (rendimenti) in ordine diverso."
    assert not np.allclose(df.close.to_numpy(), s.close.to_numpy())
    assert np.allclose(s.open.to_numpy()[1:], s.close.to_numpy()[:-1]), "Candele attaccate l'una all'altra."


def test_canarino_un_utile_che_non_dipende_dall_ordine_dei_prezzi_non_viene_creduto():
    """Misura che "guadagna" qualunque sia l'ordine delle candele (somma dei movimenti assoluti, come una
    strategia che indovina sempre perche' sbircia il futuro): fa lo stesso sui prezzi rimescolati, quindi la
    quota di canarini >= vero e' alta e il risultato NON va creduto."""
    trucco = lambda d: float(np.sum(np.abs(np.log(d.close).diff().dropna())))   # noqa: E731
    r = prova_canarino(trucco, candele(), n=20)
    assert r["quota_canarino_almeno_vero"] > 0.2


def test_canarino_un_trend_vero_si_distingue_dai_prezzi_rimescolati():
    """Misura che dipende dall'ORDINE (somma dei rendimenti delle ultime 50 candele dopo 50 in salita): su una
    serie costruita con un ciclo regolare il vero batte quasi sempre il rimescolato."""
    n = 800
    t = np.arange(n)
    c = 100 * np.exp(0.2 * np.sin(t / 40))
    o = np.concatenate([[c[0]], c[:-1]])
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c})

    def momentum(d):
        r = np.log(d.close).diff()
        segno = np.sign(r.rolling(10).sum().shift(1))
        return float((segno * r).sum())
    res = prova_canarino(momentum, df, n=30)
    assert res["quota_canarino_almeno_vero"] < 0.05


def test_canarino_rifiuta_colonne_mancanti():
    with pytest.raises(ValueError, match="mancanti"):
        prezzi_rimescolati(pd.DataFrame({"close": [1.0, 2.0]}), np.random.default_rng(0))


# ------------------------------------------------------------------ placebo
def test_placebo_direzioni_che_conoscono_il_futuro_hanno_p_value_minimo():
    r = np.random.default_rng(0).normal(0, 0.02, 300)
    res = prova_placebo(r, np.where(r > 0, 1, -1), costo_per_trade=0.001)
    assert res["p_value"] < 0.001


def test_canarino_placebo_direzioni_a_caso_non_risultano_significative():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, 300)
    res = prova_placebo(r, rng.choice((-1, 1), 300), costo_per_trade=0.001)
    assert res["p_value"] > 0.05


def test_placebo_rifiuta_direzioni_non_valide():
    with pytest.raises(ValueError):
        prova_placebo(np.array([0.01, 0.02]), np.array([1, 0]))


# ------------------------------------------------------------------ montecarlo
def test_max_drawdown_su_un_caso_fatto_a_mano():
    assert max_drawdown(np.array([0.10, -0.50, 0.20])) == pytest.approx(0.5)   # 1,1 -> 0,55: -50%


def test_canarino_montecarlo_il_drawdown_di_progetto_supera_quello_capitato_con_un_ordine_fortunato():
    """Trade ordinati dal migliore al peggiore e alternati: un ordine fortunato. Il p95 rimescolato deve essere
    piu' alto del drawdown storico, altrimenti lo strumento non vede il rischio nascosto."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.002, 0.02, 400)
    fortunato = np.empty_like(r)
    s = np.sort(r)
    fortunato[0::2], fortunato[1::2] = s[::-1][:200], s[:200]      # vincita grande, poi perdita grande, ...
    res = montecarlo_ordine(fortunato, n=500)
    assert res["drawdown_p95"] > 1.5 * res["drawdown_storico"]


def test_montecarlo_rifiuta_perdite_impossibili():
    with pytest.raises(ValueError):
        montecarlo_ordine(np.array([0.1, -1.0]))


# ------------------------------------------------------------------ dati del futuro
def test_segnale_onesto_risulta_pulito():
    onesto = lambda d: (d.close > d.close.rolling(20).mean()).astype(int)   # noqa: E731
    assert prova_futuro(onesto, candele(), k=400)["pulito"]


@pytest.mark.parametrize("truccato", [
    lambda d: (d.close.shift(-1) > d.close).astype(int),                                 # guarda la candela dopo
    lambda d: (d.close > d.close.mean()).astype(int),                                    # media di TUTTA la serie
    lambda d: (d.close > d.close.rolling(21, center=True).mean()).astype(int),           # media centrata
])
def test_canarino_segnali_che_usano_il_futuro_vengono_scoperti(truccato):
    r = prova_futuro(truccato, candele(), k=400)
    assert not r["pulito"] and len(r["posizioni_diverse"]) > 0


# ------------------------------------------------------------------ ricorsiva
def test_media_semplice_non_dipende_dalla_lunghezza_della_storia():
    sma = lambda d: float(d.close.rolling(20).mean().iloc[-1])   # noqa: E731
    r = prova_ricorsiva(sma, candele(), finestra=100, istanti=range(200, 600, 50))
    assert r["diversi"] == 0


def test_canarino_un_valore_normalizzato_su_tutta_la_storia_ricevuta_viene_scoperto():
    """z-score rispetto alla media di TUTTE le candele ricevute: cambia con la lunghezza della storia, come un
    modello addestrato su tutti i dati (es. HMM)."""
    z = lambda d: float((d.close.iloc[-1] - d.close.mean()) / d.close.std())   # noqa: E731
    r = prova_ricorsiva(z, candele(deriva=0.001), finestra=100, istanti=range(200, 600, 50))
    assert r["quota_diversi"] > 0.9


# ------------------------------------------------------------------ report firmato
def test_report_valido_e_canarino_numero_ritoccato_a_mano(tmp_path):
    ris, dati, rep = tmp_path / "ris.json", tmp_path / "dati.csv", tmp_path / "report.json"
    ris.write_text(json.dumps({"pf": 0.85, "trade": 337}))
    dati.write_text("a,b\n1,2\n")
    crea(str(ris), str(rep), [str(dati)])
    assert verifica(str(rep)) == []
    r = json.loads(rep.read_text())
    r["risultati"]["pf"] = 2.8                                   # il "certificato" ritoccato
    rep.write_text(json.dumps(r))
    assert any("non coincidono" in p for p in verifica(str(rep)))


def test_canarino_report_dato_sorgente_cambiato(tmp_path):
    ris, dati, rep = tmp_path / "ris.json", tmp_path / "dati.csv", tmp_path / "report.json"
    ris.write_text(json.dumps({"pf": 1.0}))
    dati.write_text("a\n1\n")
    crea(str(ris), str(rep), [str(dati)])
    dati.write_text("a\n2\n")
    assert any("cambiato" in p for p in verifica(str(rep)))


# ------------------------------------------------------------------ duplicati
def test_canarino_due_copie_dello_stesso_modulo_e_quale_viene_importata(tmp_path):
    (tmp_path / "pacchetto").mkdir()
    (tmp_path / "pacchetto" / "__init__.py").write_text("")
    (tmp_path / "pacchetto" / "strategia_xyz123.py").write_text("V = 1\n")
    (tmp_path / "vecchio").mkdir()
    (tmp_path / "vecchio" / "strategia_xyz123.py").write_text("V = 0\n")
    d = duplicati(tmp_path)
    assert "strategia_xyz123.py" in d and len(d["strategia_xyz123.py"]) == 2
    origin = copia_importata(tmp_path, "pacchetto.strategia_xyz123")
    assert origin is not None and origin.endswith(str(tmp_path / "pacchetto" / "strategia_xyz123.py"))


def test_nessun_duplicato_in_una_cartella_pulita(tmp_path):
    (tmp_path / "a.py").write_text("")
    (tmp_path / "b.py").write_text("")
    assert duplicati(tmp_path) == {}
