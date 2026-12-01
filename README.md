🇬🇧 English | [🇮🇹 Italiano](README.it.md)

# Strategy checks: test a trading backtest before you trust it

Small Python tools that try to **prove a backtest wrong**. They work with any strategy and contain none.
They come from a real project (FAST, a crypto bot for Bybit perpetuals) after months of "too good" results that
turned out to be mistakes: hand-written performance certificates, future data leaking into signals, parameters
picked by looking at the data, and backtests that measured a different bot from the one running live.

Ground rule: a result is credible only if it holds **outside the period it was chosen on**, with **nearby
parameters**, and it **beats chance** (canary and placebo).

| Tool | Question it answers | Raises the alarm when |
|---|---|---|
| `canary.py` | Does the strategy read the market, or do the numbers come from something else? | it does as well on shuffled prices |
| `placebo.py` | Does the direction of the trades (long/short) really matter? | random directions do as well (high p-value) |
| `montecarlo.py` | How much worse could it have gone with the same trades? | the 95% drawdown is far above the backtest's |
| `lookahead.py` | Do the signals use later candles? | changing the future changes past signals |
| `recursive.py` | Does the backtest see the same data as the live bot? | the value changes with the length of history |
| `signed_report.py` | Are the report's numbers the ones actually produced? | a file or a number was changed |
| `find_duplicates.py` | Which copy of a module is actually imported? | the same file exists in several folders |

## A real example
`recursive.py` was written after this check on FAST: the live bot gave its strategy the last 400 hourly candles,
while the backtest gave it the whole history. Indicators (RSI, ATR, Hurst) matched to 1e-10, but the HMM regime
model, trained on the data it received, disagreed in **60 of 120** sampled moments, and **5 of 6** entry signals did
not match. Every backtest until then had measured a bot that would never run.

## Install
Python 3.10+, `pip install -r requirements.txt` (numpy and pandas only; pytest for the tests).
Tests: `python -m pytest -q`. Every tool has a case built on purpose where it MUST raise the alarm, and each test
was checked by breaking the tool on purpose and watching the test fail.

## Examples
```python
from strategy_checks.canary import canary_test
r = canary_test(lambda candles: net_profit_factor_of_my_strategy(candles), candles, n=20)
print(r["real"], r["canary_median"], r["share_canary_at_least_real"])    # high share = not credible

from strategy_checks.lookahead import lookahead_test
print(lookahead_test(my_signals, candles, k=len(candles) // 2)["clean"])  # False = future data

from strategy_checks.recursive import recursive_test
r = recursive_test(lambda c: my_strategy_decision(c), candles, window=400, times=range(1000, 5000, 40))
print(r["share_different"])                                               # > 0 = backtest differs from live

from strategy_checks.montecarlo import montecarlo_order
print(montecarlo_order(net_returns_per_trade)["drawdown_p95"])
```
Command line:
```
python -m strategy_checks.signed_report create results.json report.json data.parquet strategy.py config.json
python -m strategy_checks.signed_report verify report.json
python -m strategy_checks.find_duplicates C:\projects\my_bot my_bot.strategy
```

## What these tools do NOT do
They do not tell you a strategy will make money. They tell you when a result should **not** be believed. Passing
every check is necessary, not sufficient: real costs, liquidity, delisted coins and time still apply.

Not financial advice. Use at your own risk. MIT license.
