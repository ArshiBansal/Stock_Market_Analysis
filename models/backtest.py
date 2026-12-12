"""
Zephyr – Backtesting engine
Simple event-driven backtest with transaction costs, slippage and position sizing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from utils.metrics import max_drawdown, sharpe_ratio, value_at_risk


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000.0
    position_size: float = 1.0  # fraction of capital per trade
    transaction_cost_bps: float = 1.0  # bps per side
    slippage_bps: float = 0.5  # bps per side
    stop_loss: Optional[float] = None  # e.g. -0.05 for 5%


@dataclass
class BacktestResult:
    config: BacktestConfig
    equity_curve: pd.Series
    returns: pd.Series
    trades: int
    win_rate: float
    total_return: float
    sharpe: float
    max_dd: float
    var: float
    final_value: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_capital": self.config.initial_capital,
            "final_value": round(self.final_value, 2),
            "total_return_pct": round(self.total_return * 100, 2),
            "trades": self.trades,
            "win_rate_pct": round(self.win_rate * 100, 2),
            "sharpe": round(self.sharpe, 3),
            "max_drawdown_pct": round(self.max_dd, 2),
            "var_pct": round(self.var, 2),
        }


def run_backtest(
    prices: pd.Series,
    signals: np.ndarray,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """
    Backtest a directional signal series on price data.

    Signals are observed at each close and executed at the next observed close.
    The final signal is therefore never executed. New positions are not opened
    on the final observation because no later price is available to measure them.
    position_size: fraction of capital deployed per trade.
    """
    if config is None:
        config = BacktestConfig()

    _validate_config(config)

    prices = pd.Series(prices).astype(float)
    n = len(prices)
    if n == 0:
        raise ValueError("prices must not be empty")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and greater than zero")

    signals = np.asarray(signals, dtype=float)
    if signals.ndim != 1 or len(signals) != n:
        raise ValueError("signals must align with prices")
    if not np.isfinite(signals).all():
        raise ValueError("signals must contain only finite values")

    cash = float(config.initial_capital)
    position = 0.0  # shares held
    entry_price = 0.0
    entry_fee = 0.0
    equity = np.zeros(n)
    trades = 0
    wins = 0
    cost_rate = (config.transaction_cost_bps + config.slippage_bps) / 1e4

    def close_position(price: float) -> None:
        nonlocal cash, position, entry_price, entry_fee, trades, wins

        exit_fee = abs(position * price) * cost_rate
        realized_pnl = position * (price - entry_price) - entry_fee - exit_fee
        cash += position * price - exit_fee
        wins += realized_pnl > 0
        trades += 1
        position = 0.0
        entry_price = 0.0
        entry_fee = 0.0

    for i in range(n):
        price = float(prices.iloc[i])
        signal = float(np.sign(signals[i - 1])) if i > 0 else 0.0

        stop_hit = False
        if position != 0 and config.stop_loss is not None:
            position_return = np.sign(position) * (price - entry_price) / entry_price
            stop_hit = position_return <= config.stop_loss

        if position != 0 and (signal != np.sign(position) or stop_hit):
            close_position(price)

        if (
            position == 0
            and signal != 0
            and not stop_hit
            and config.position_size > 0
            and i < n - 1
        ):
            trade_capital = (cash + position * price) * config.position_size
            position = signal * trade_capital / price
            entry_fee = trade_capital * cost_rate
            cash -= position * price + entry_fee
            entry_price = price

        equity[i] = cash + position * price

    if position != 0:
        close_position(float(prices.iloc[-1]))
        equity[-1] = cash

    equity_series = pd.Series(equity, index=prices.index)
    returns_series = equity_series.pct_change().fillna(0)

    total_return = equity_series.iloc[-1] / config.initial_capital - 1
    return BacktestResult(
        config=config,
        equity_curve=equity_series,
        returns=returns_series,
        trades=trades,
        win_rate=(wins / trades) if trades else 0.0,
        total_return=total_return,
        sharpe=sharpe_ratio(returns_series),
        max_dd=max_drawdown(returns_series),
        var=value_at_risk(returns_series),
        final_value=float(equity_series.iloc[-1]),
    )


def run_buy_and_hold(
    prices: pd.Series,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Run a cost-matched long-only benchmark using the same delayed fill rule."""
    config = config or BacktestConfig()
    benchmark_config = replace(config, stop_loss=None)
    prices = pd.Series(prices)
    return run_backtest(prices, np.ones(len(prices)), benchmark_config)


def _validate_config(config: BacktestConfig) -> None:
    numeric_fields = {
        "initial_capital": config.initial_capital,
        "position_size": config.position_size,
        "transaction_cost_bps": config.transaction_cost_bps,
        "slippage_bps": config.slippage_bps,
    }
    for name, value in numeric_fields.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")

    if config.initial_capital <= 0:
        raise ValueError("initial_capital must be greater than zero")
    if not 0 <= config.position_size <= 1:
        raise ValueError("position_size must be between zero and one")
    if config.transaction_cost_bps < 0 or config.slippage_bps < 0:
        raise ValueError("transaction costs and slippage must not be negative")
    if config.transaction_cost_bps + config.slippage_bps >= 10_000:
        raise ValueError("combined transaction costs and slippage must be below 10000 bps")
    if config.stop_loss is not None:
        if (
            isinstance(config.stop_loss, bool)
            or not isinstance(config.stop_loss, (int, float, np.number))
            or not math.isfinite(float(config.stop_loss))
            or not -1 <= config.stop_loss < 0
        ):
            raise ValueError("stop_loss must be a finite negative fraction no lower than -1")
