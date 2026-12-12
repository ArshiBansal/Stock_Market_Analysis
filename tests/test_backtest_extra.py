"""
Zephyr – Unit tests for the backtest engine with generated signals
(models/backtest.py + models/signals.py)
"""

import numpy as np
import pandas as pd
import pytest

from models.backtest import run_backtest, run_buy_and_hold, BacktestConfig
from models.signals import signals_from_predictions


def _prices(n=60):
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    rng = np.random.default_rng(1)
    close = 100 * np.cumprod(1 + rng.normal(0.001, 0.01, n))
    return pd.Series(close, index=idx)


def test_backtest_basic_fields():
    prices = _prices()
    preds = np.random.default_rng(2).normal(0, 0.01, len(prices))
    signals = signals_from_predictions(preds, threshold=0.0)

    result = run_backtest(prices, signals, BacktestConfig())

    assert result.trades >= 0
    assert 0.0 <= result.win_rate <= 1.0
    assert result.final_value > 0
    assert result.total_return >= -1.0
    assert len(result.equity_curve) == len(prices)


def test_backtest_signal_length_mismatch():
    prices = _prices(30)
    signals = np.array([1, 0, -1])
    with pytest.raises(ValueError):
        run_backtest(prices, signals)


def test_backtest_all_flat_no_trades():
    prices = _prices()
    signals = np.zeros(len(prices), dtype=int)
    result = run_backtest(prices, signals, BacktestConfig())
    assert result.trades == 0
    assert result.final_value == pytest.approx(BacktestConfig().initial_capital)


@pytest.mark.parametrize(
    ("prices", "signals", "expected_value"),
    [
        ([100, 110, 120], [1, 0, 0], 10_909.090909),
        ([100, 90, 80], [-1, 0, 0], 11_111.111111),
    ],
)
def test_backtest_executes_signals_at_the_next_observation_close(
    prices, signals, expected_value
):
    result = run_backtest(
        pd.Series(prices),
        np.array(signals),
        BacktestConfig(transaction_cost_bps=0, slippage_bps=0),
    )

    assert result.final_value == pytest.approx(expected_value)
    assert result.equity_curve.iloc[-1] == pytest.approx(expected_value)
    assert result.trades == 1


def test_backtest_does_not_trade_on_the_signal_close():
    result = run_backtest(
        pd.Series([100, 110, 120]),
        np.array([1, 0, 0]),
        BacktestConfig(transaction_cost_bps=0, slippage_bps=0),
    )

    assert result.equity_curve.iloc[0] == pytest.approx(10_000)
    assert result.equity_curve.iloc[1] == pytest.approx(10_000)
    assert result.final_value == pytest.approx(10_909.090909)


@pytest.mark.parametrize(
    ("prices", "signals"),
    [
        ([100, 110], [1, 0]),
        ([100, 110], [0, 1]),
        ([100, 110, 120], [0, 1, 1]),
    ],
)
def test_backtest_ignores_signals_without_a_following_price(prices, signals):
    result = run_backtest(
        pd.Series(prices),
        np.array(signals),
        BacktestConfig(transaction_cost_bps=0, slippage_bps=0),
    )

    assert result.trades == 0
    assert result.final_value == pytest.approx(10_000)


def test_backtest_closing_position_accounts_for_both_sides_costs():
    result = run_backtest(
        pd.Series([100, 100, 100]),
        np.array([1, 0, 0]),
        BacktestConfig(transaction_cost_bps=10, slippage_bps=0),
    )

    assert result.final_value == pytest.approx(9_980)


def test_buy_and_hold_uses_same_execution_and_costs_without_strategy_stop_loss():
    prices = pd.Series([100, 100, 80, 100])
    config = BacktestConfig(
        transaction_cost_bps=0,
        slippage_bps=0,
        stop_loss=-0.05,
    )

    result = run_buy_and_hold(prices, config)

    assert result.final_value == pytest.approx(10_000)
    assert result.trades == 1
    assert result.config.stop_loss is None


@pytest.mark.parametrize(
    "config",
    [
        BacktestConfig(initial_capital=0),
        BacktestConfig(position_size=-0.1),
        BacktestConfig(position_size=1.1),
        BacktestConfig(transaction_cost_bps=-1),
        BacktestConfig(slippage_bps=10_000),
        BacktestConfig(stop_loss=0.1),
    ],
)
def test_backtest_rejects_invalid_configuration(config):
    with pytest.raises(ValueError):
        run_backtest(pd.Series([100]), np.array([0]), config)


@pytest.mark.parametrize(
    ("prices", "signals"),
    [
        ([], []),
        ([0], [1]),
        ([100, np.nan], [1, 0]),
        ([100], [np.inf]),
    ],
)
def test_backtest_rejects_invalid_inputs(prices, signals):
    with pytest.raises(ValueError):
        run_backtest(pd.Series(prices), np.array(signals))