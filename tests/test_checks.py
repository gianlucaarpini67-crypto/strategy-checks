"""Every tool has at least one case where it MUST raise the alarm (canary) and one where it must not."""
import json

import numpy as np
import pandas as pd
import pytest

from strategy_checks.canary import canary_test, shuffled_prices
from strategy_checks.find_duplicates import duplicates, imported_copy
from strategy_checks.lookahead import lookahead_test
from strategy_checks.montecarlo import max_drawdown, montecarlo_order
from strategy_checks.placebo import placebo_test
from strategy_checks.recursive import recursive_test
from strategy_checks.signed_report import create, verify


def candles(n=600, seed=1, drift=0.0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    o = np.concatenate([[100.0], c[:-1]])
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c})


# ------------------------------------------------------------------ canary
def test_shuffled_prices_keep_the_candles_but_not_their_order():
    df = candles()
    s = shuffled_prices(df, np.random.default_rng(0))
    assert np.allclose(np.sort((df.close / df.open).to_numpy()), np.sort((s.close / s.open).to_numpy())), \
        "Same candles (returns) in a different order."
    assert not np.allclose(df.close.to_numpy(), s.close.to_numpy())
    assert np.allclose(s.open.to_numpy()[1:], s.close.to_numpy()[:-1]), "Candles chained one after the other."


def test_canary_a_profit_that_does_not_depend_on_price_order_is_not_trusted():
    """A metric that "wins" whatever the order of the candles (sum of absolute moves, like a strategy that is always
    right because it peeks at the future) does the same on shuffled prices, so the share of canaries >= real is
    high and the result must NOT be trusted."""
    cheat = lambda d: float(np.sum(np.abs(np.log(d.close).diff().dropna())))   # noqa: E731
    assert canary_test(cheat, candles(), n=20)["share_canary_at_least_real"] > 0.2


def test_canary_a_real_pattern_stands_out_from_shuffled_prices():
    """A metric that depends on ORDER (momentum) on a series built with a regular cycle: the real series beats
    the shuffled ones almost every time."""
    t = np.arange(800)
    c = 100 * np.exp(0.2 * np.sin(t / 40))
    o = np.concatenate([[c[0]], c[:-1]])
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c})

    def momentum(d):
        r = np.log(d.close).diff()
        return float((np.sign(r.rolling(10).sum().shift(1)) * r).sum())
    assert canary_test(momentum, df, n=30)["share_canary_at_least_real"] < 0.05


def test_canary_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing"):
        shuffled_prices(pd.DataFrame({"close": [1.0, 2.0]}), np.random.default_rng(0))


# ------------------------------------------------------------------ placebo
def test_placebo_directions_that_know_the_future_get_the_minimum_p_value():
    r = np.random.default_rng(0).normal(0, 0.02, 300)
    assert placebo_test(r, np.where(r > 0, 1, -1), cost_per_trade=0.001)["p_value"] < 0.001


def test_canary_placebo_random_directions_are_not_significant():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, 300)
    assert placebo_test(r, rng.choice((-1, 1), 300), cost_per_trade=0.001)["p_value"] > 0.05


def test_placebo_rejects_invalid_directions():
    with pytest.raises(ValueError):
        placebo_test(np.array([0.01, 0.02]), np.array([1, 0]))


# ------------------------------------------------------------------ montecarlo
def test_max_drawdown_on_a_hand_made_case():
    assert max_drawdown(np.array([0.10, -0.50, 0.20])) == pytest.approx(0.5)   # 1.1 -> 0.55: -50%


def test_canary_montecarlo_planned_drawdown_exceeds_the_one_from_a_lucky_order():
    """Trades alternated big win / big loss: a lucky order. The shuffled p95 must be well above the historical
    drawdown, otherwise the tool does not see the hidden risk."""
    s = np.sort(np.random.default_rng(3).normal(0.002, 0.02, 400))
    lucky = np.empty_like(s)
    lucky[0::2], lucky[1::2] = s[::-1][:200], s[:200]
    res = montecarlo_order(lucky, n=500)
    assert res["drawdown_p95"] > 1.5 * res["historical_drawdown"]


def test_share_losing_tells_a_real_edge_from_zero():
    """Shuffling alone never changes the final result (a product does not depend on order), so share_losing must
    come from resampling. With a real edge it is near 0; with zero mean it is somewhere in the middle."""
    rng = np.random.default_rng(11)
    edge = rng.normal(0.004, 0.01, 300)
    zero = rng.normal(0.0, 0.01, 300)
    zero = zero - zero.mean()
    assert montecarlo_order(edge, n=1000)["share_losing"] < 0.01
    assert 0.3 < montecarlo_order(zero, n=1000)["share_losing"] < 0.8


def test_montecarlo_rejects_impossible_losses():
    with pytest.raises(ValueError):
        montecarlo_order(np.array([0.1, -1.0]))


# ------------------------------------------------------------------ look-ahead
def test_an_honest_signal_is_clean():
    honest = lambda d: (d.close > d.close.rolling(20).mean()).astype(int)   # noqa: E731
    assert lookahead_test(honest, candles(), k=400)["clean"]


@pytest.mark.parametrize("cheating", [
    lambda d: (d.close.shift(-1) > d.close).astype(int),                          # looks at the next candle
    lambda d: (d.close > d.close.mean()).astype(int),                             # mean of the WHOLE series
    lambda d: (d.close > d.close.rolling(21, center=True).mean()).astype(int),    # centred average
])
def test_canary_signals_using_future_data_are_caught(cheating):
    r = lookahead_test(cheating, candles(), k=400)
    assert not r["clean"] and len(r["different_positions"]) > 0


# ------------------------------------------------------------------ recursive
def test_a_simple_average_does_not_depend_on_history_length():
    sma = lambda d: float(d.close.rolling(20).mean().iloc[-1])   # noqa: E731
    assert recursive_test(sma, candles(), window=100, times=range(200, 600, 50))["different"] == 0


def test_canary_a_value_normalised_on_all_received_history_is_caught():
    """z-score against the mean of ALL candles received: it changes with history length, like a model trained on
    all the data it is given (e.g. an HMM)."""
    z = lambda d: float((d.close.iloc[-1] - d.close.mean()) / d.close.std())   # noqa: E731
    r = recursive_test(z, candles(drift=0.001), window=100, times=range(200, 600, 50))
    assert r["share_different"] > 0.9


# ------------------------------------------------------------------ signed report
def test_valid_report_and_canary_number_edited_by_hand(tmp_path):
    res, data, rep = tmp_path / "res.json", tmp_path / "data.csv", tmp_path / "report.json"
    res.write_text(json.dumps({"pf": 0.85, "trades": 337}))
    data.write_text("a,b\n1,2\n")
    create(str(res), str(rep), [str(data)])
    assert verify(str(rep)) == []
    r = json.loads(rep.read_text())
    r["results"]["pf"] = 2.8                                     # the "certificate" edited by hand
    rep.write_text(json.dumps(r))
    assert any("do not match" in p for p in verify(str(rep)))


def test_canary_report_source_data_changed(tmp_path):
    res, data, rep = tmp_path / "res.json", tmp_path / "data.csv", tmp_path / "report.json"
    res.write_text(json.dumps({"pf": 1.0}))
    data.write_text("a\n1\n")
    create(str(res), str(rep), [str(data)])
    data.write_text("a\n2\n")
    assert any("changed" in p for p in verify(str(rep)))


# ------------------------------------------------------------------ duplicates
def test_canary_two_copies_of_the_same_module_and_which_one_is_imported(tmp_path):
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "__init__.py").write_text("")
    (tmp_path / "package" / "strategy_xyz123.py").write_text("V = 1\n")
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "strategy_xyz123.py").write_text("V = 0\n")
    d = duplicates(tmp_path)
    assert "strategy_xyz123.py" in d and len(d["strategy_xyz123.py"]) == 2
    origin = imported_copy(tmp_path, "package.strategy_xyz123")
    assert origin is not None and origin.endswith(str(tmp_path / "package" / "strategy_xyz123.py"))


def test_no_duplicates_in_a_clean_folder(tmp_path):
    (tmp_path / "a.py").write_text("")
    (tmp_path / "b.py").write_text("")
    assert duplicates(tmp_path) == {}
