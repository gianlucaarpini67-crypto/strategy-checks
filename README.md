# Strumenti di verifica per strategie di trading

Piccoli strumenti Python per **non fidarsi** di un backtest prima di averlo messo alla prova: da usare su qualunque
strategia, non contengono nessuna strategia. Nati dal progetto FAST dopo mesi di risultati "troppo belli" che si
sono rivelati errori: certificati scritti a mano, dati del futuro, parametri scelti guardando i dati, backtest che
misuravano un bot diverso da quello vero.

Regola di fondo: un risultato e' credibile solo se regge **fuori dal periodo in cui e' stato scelto**, con
**parametri vicini**, e **batte il caso** (canarino e placebo).

| Strumento | Domanda a cui risponde | Allarme quando |
|---|---|---|
| `canarino.py` | La strategia legge il mercato o i numeri vengono da altro? | fa altrettanto su prezzi rimescolati |
| `placebo.py` | La direzione dei trade (long/short) conta davvero? | direzioni a caso fanno uguale (p-value alto) |
| `montecarlo.py` | Quanto poteva andare peggio con gli stessi trade? | drawdown al 95% molto sopra quello del backtest |
| `futuro.py` | I segnali usano candele successive? | cambiando il futuro cambiano i segnali passati |
| `ricorsiva.py` | Il backtest vede gli stessi dati del bot dal vivo? | il valore cambia con la lunghezza della storia |
| `report_firmato.py` | I numeri del report sono quelli prodotti davvero? | un file o un numero e' stato cambiato |
| `trova_duplicati.py` | Quale copia di un modulo viene importata? | lo stesso file esiste in piu' cartelle |

## Installazione
Python 3.10 o piu' recente, `pip install -r requirements.txt` (solo numpy e pandas; pytest per i test).
Test: `python -m pytest -q` (ogni strumento ha un caso costruito apposta in cui DEVE dare l'allarme).

## Esempi
```python
from verifica.canarino import prova_canarino
r = prova_canarino(lambda candele: profit_factor_della_mia_strategia(candele), candele, n=20)
print(r["vero"], r["canarino_mediano"], r["quota_canarino_almeno_vero"])   # quota alta = non credibile

from verifica.futuro import prova_futuro
print(prova_futuro(miei_segnali, candele, k=len(candele) // 2)["pulito"])   # False = dati del futuro

from verifica.ricorsiva import prova_ricorsiva
r = prova_ricorsiva(lambda c: decisione_della_mia_strategia(c), candele, finestra=400, istanti=range(1000, 5000, 40))
print(r["quota_diversi"])                                                   # > 0 = backtest diverso dal live

from verifica.montecarlo import montecarlo_ordine
print(montecarlo_ordine(rendimenti_netti_per_trade)["drawdown_p95"])
```
Riga di comando:
```
python -m verifica.report_firmato crea risultati.json report.json dati.parquet strategia.py config.json
python -m verifica.report_firmato verifica report.json
python -m verifica.trova_duplicati C:\progetti\mio_bot mio_bot.strategia
```

## Cosa NON fanno
Non dicono se una strategia guadagnera'. Dicono quando un risultato **non** va creduto. Superare tutte le prove e'
necessario, non sufficiente: restano i costi reali, la liquidita', le monete tolte dal listino e il tempo.

Nessun consiglio finanziario. Uso a proprio rischio. Licenza MIT.
