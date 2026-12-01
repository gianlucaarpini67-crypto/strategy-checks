[🇬🇧 English](README.md) | 🇮🇹 Italiano

# Strumenti di verifica: metti alla prova un backtest prima di fidarti

Piccoli strumenti Python che cercano di **smentire un backtest**. Funzionano con qualunque strategia e non ne
contengono nessuna. Nascono da un progetto vero (FAST, un bot crypto per i perpetual di Bybit) dopo mesi di
risultati "troppo belli" che si sono rivelati errori: certificati di performance scritti a mano, dati del futuro
finiti nei segnali, parametri scelti guardando i dati, backtest che misuravano un bot diverso da quello dal vivo.

Regola di fondo: un risultato e' credibile solo se regge **fuori dal periodo in cui e' stato scelto**, con
**parametri vicini**, e **batte il caso** (canarino e placebo).

| Strumento | Domanda a cui risponde | Allarme quando |
|---|---|---|
| `canary.py` (canarino) | La strategia legge il mercato o i numeri vengono da altro? | fa altrettanto su prezzi rimescolati |
| `placebo.py` | La direzione dei trade (long/short) conta davvero? | direzioni a caso fanno uguale (p-value alto) |
| `montecarlo.py` | Quanto poteva andare peggio con gli stessi trade? | il drawdown al 95% e' molto sopra quello del backtest |
| `lookahead.py` (dati del futuro) | I segnali usano candele successive? | cambiando il futuro cambiano i segnali passati |
| `recursive.py` (prova ricorsiva) | Il backtest vede gli stessi dati del bot dal vivo? | il valore cambia con la lunghezza della storia |
| `signed_report.py` (report firmato) | I numeri del report sono quelli prodotti davvero? | un file o un numero e' stato cambiato |
| `find_duplicates.py` (trova duplicati) | Quale copia di un modulo viene importata? | lo stesso file esiste in piu' cartelle |

Il codice e' in inglese (nomi delle funzioni e commenti), cosi' lo puo' usare chiunque.

## Un esempio vero
`recursive.py` e' nato da questo controllo su FAST: dal vivo la strategia riceveva le ultime 400 candele orarie,
nel backtest tutta la storia. Gli indicatori (RSI, ATR, Hurst) coincidevano fino a 1e-10, ma il modello di regime
HMM, addestrato sui dati ricevuti, era diverso in **60 istanti su 120** e **5 segnali di ingresso su 6** non
coincidevano. Tutti i backtest fatti fino a quel giorno misuravano un bot che non sarebbe mai andato dal vivo.

## Installazione
Python 3.10 o piu' recente, `pip install -r requirements.txt` (solo numpy e pandas; pytest per i test).
Test: `python -m pytest -q`. Ogni strumento ha un caso costruito apposta in cui DEVE dare l'allarme, e ogni test e'
stato controllato rompendo apposta lo strumento e vedendo il test fallire.

## Esempi
```python
from strategy_checks.canary import canary_test
r = canary_test(lambda candele: profit_factor_netto_della_mia_strategia(candele), candele, n=20)
print(r["real"], r["canary_median"], r["share_canary_at_least_real"])    # quota alta = non credibile

from strategy_checks.lookahead import lookahead_test
print(lookahead_test(miei_segnali, candele, k=len(candele) // 2)["clean"])  # False = dati del futuro

from strategy_checks.recursive import recursive_test
r = recursive_test(lambda c: decisione_della_mia_strategia(c), candele, window=400, times=range(1000, 5000, 40))
print(r["share_different"])                                               # > 0 = backtest diverso dal live

from strategy_checks.montecarlo import montecarlo_order
print(montecarlo_order(rendimenti_netti_per_trade)["drawdown_p95"])
```
Riga di comando:
```
python -m strategy_checks.signed_report create risultati.json report.json dati.parquet strategia.py config.json
python -m strategy_checks.signed_report verify report.json
python -m strategy_checks.find_duplicates C:\progetti\mio_bot mio_bot.strategia
```

## Cosa NON fanno
Non dicono se una strategia guadagnera'. Dicono quando un risultato **non** va creduto. Superare tutte le prove e'
necessario, non sufficiente: restano i costi reali, la liquidita', le monete tolte dal listino e il tempo.

Nessun consiglio finanziario. Uso a proprio rischio. Licenza MIT.
