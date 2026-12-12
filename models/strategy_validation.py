"""Out-of-sample walk-forward validation for signal-driven strategies."""

from __future__ import annotations

import math
from numbers import Real
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import BASELINE_MODELS
from models.backtest import BacktestConfig, run_backtest, run_buy_and_hold
from models.baselines import NaiveLastClose, NaiveLastReturn
from models.ml_models import ML_MODEL_MAP, get_ml_model
from models.signals import signals_from_predictions, signals_from_predictions_strided


def _validate_positive_integer(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")


def _validate_scenarios(values: Iterable[float], name: str, allow_zero: bool) -> tuple[float, ...]:
    scenarios = tuple(float(value) for value in values)
    if not scenarios:
        raise ValueError(f"{name} must contain at least one value")
    lower_bound = 0.0 if allow_zero else 0.0
    if any(
        not math.isfinite(value)
        or value < lower_bound
        or (not allow_zero and value == 0)
        for value in scenarios
    ):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} values must be finite and {qualifier}")
    return tuple(sorted(set(scenarios)))


def threshold_scenarios(selected_threshold: float, maximum: float = 0.05) -> tuple[float, ...]:
    """Return a small local sensitivity grid that always includes the selected threshold."""
    if (
        isinstance(selected_threshold, bool)
        or not isinstance(selected_threshold, Real)
        or not math.isfinite(selected_threshold)
        or selected_threshold < 0
        or selected_threshold > maximum
    ):
        raise ValueError("selected_threshold must be a finite value within the supported range")
    step = max(0.001, float(selected_threshold) * 0.25)
    return tuple(sorted({
        max(0.0, float(selected_threshold) - step),
        float(selected_threshold),
        min(maximum, float(selected_threshold) + step),
    }))


def _make_model(model_name: str, horizon: int):
    if model_name == "NaiveLastClose":
        return NaiveLastClose()
    if model_name == "NaiveLastReturn":
        return NaiveLastReturn(horizon=horizon)
    if model_name in ML_MODEL_MAP:
        return get_ml_model(model_name, scale=True)
    if model_name in BASELINE_MODELS:
        raise ValueError(f"Unsupported baseline model for backtesting: {model_name}")
    raise ValueError(f"Unknown strategy model: {model_name}")


def _simple_model_parameters(model) -> dict:
    if not callable(getattr(model, "get_params", None)):
        return {}
    parameters = {}
    for key, value in model.get_params(deep=True).items():
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            parameters[key] = value
    return parameters


def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.Series,
    prices: pd.Series,
    model_name: str,
    config: Optional[BacktestConfig] = None,
    n_splits: int = 5,
    horizon: int = 1,
    signal_threshold: float = 0.0,
    thresholds: Optional[Iterable[float]] = None,
    cost_multipliers: Iterable[float] = (1.0, 2.0, 3.0),
    stride: int = 1,
) -> pd.DataFrame:
    """
    Fit each model only on its expanding training window and backtest later rows.

    Every fold purges ``horizon`` supervised observations between train and test.
    A prediction for a test row becomes a signal at that close and the backtest
    engine executes it at the next observed close. Threshold and cost variants
    reuse each fold's predictions; they do not refit the model.
    """
    _validate_positive_integer(n_splits, "n_splits", minimum=2)
    _validate_positive_integer(horizon, "horizon")
    _validate_positive_integer(stride, "stride")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or not isinstance(prices, pd.Series):
        raise ValueError("X must be a DataFrame and y and prices must be Series")
    if X.empty or not X.index.equals(y.index) or not X.index.equals(prices.index):
        raise ValueError("X, y, and prices must be non-empty and have identical indexes")
    if not isinstance(X.index, pd.DatetimeIndex):
        raise ValueError("walk-forward strategy evaluation requires a DatetimeIndex")
    if not X.index.is_monotonic_increasing or X.index.has_duplicates:
        raise ValueError("X, y, and prices indexes must be unique and chronological")

    if config is None:
        config = BacktestConfig()
    selected_thresholds = _validate_scenarios(
        thresholds if thresholds is not None else threshold_scenarios(signal_threshold),
        "thresholds",
        allow_zero=True,
    )
    if any(value > 0.05 for value in selected_thresholds):
        raise ValueError("thresholds must not exceed 0.05")
    selected_multipliers = _validate_scenarios(
        cost_multipliers, "cost_multipliers", allow_zero=False
    )

    splitter = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
    records = []
    model_parameters = None
    for fold_number, (train_positions, test_positions) in enumerate(splitter.split(X), start=1):
        X_train = X.iloc[train_positions]
        y_train = y.iloc[train_positions]
        X_test = X.iloc[test_positions]
        prices_test = prices.iloc[test_positions]

        model = _make_model(model_name, horizon)
        if model_parameters is None:
            model_parameters = _simple_model_parameters(model)
        model.fit(X_train, y_train)
        predictions = np.asarray(model.predict(X_test), dtype=float).reshape(-1)
        if len(predictions) != len(X_test) or not np.isfinite(predictions).all():
            raise ValueError(f"model returned invalid predictions in fold {fold_number}")

        for threshold in selected_thresholds:
            if stride == 1:
                signals = signals_from_predictions(predictions, threshold=threshold)
            else:
                signals = signals_from_predictions_strided(
                    predictions, threshold=threshold, stride=stride
                )
            for multiplier in selected_multipliers:
                scenario_config = BacktestConfig(
                    initial_capital=config.initial_capital,
                    position_size=config.position_size,
                    transaction_cost_bps=config.transaction_cost_bps * multiplier,
                    slippage_bps=config.slippage_bps * multiplier,
                    stop_loss=config.stop_loss,
                )
                strategy_result = run_backtest(prices_test, signals, scenario_config)
                benchmark_result = run_buy_and_hold(prices_test, scenario_config)
                records.append({
                    "fold": fold_number,
                    "train_start": X_train.index[0].isoformat(),
                    "train_end": X_train.index[-1].isoformat(),
                    "test_start": X_test.index[0].isoformat(),
                    "test_end": X_test.index[-1].isoformat(),
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "signal_threshold": threshold,
                    "stride": stride,
                    "cost_multiplier": multiplier,
                    "transaction_cost_bps": scenario_config.transaction_cost_bps,
                    "slippage_bps": scenario_config.slippage_bps,
                    "strategy_return_pct": strategy_result.total_return * 100,
                    "benchmark_return_pct": benchmark_result.total_return * 100,
                    "excess_return_pct_points": (
                        strategy_result.total_return - benchmark_result.total_return
                    ) * 100,
                    "max_drawdown_pct": strategy_result.max_dd,
                    "trades": strategy_result.trades,
                    "win_rate_pct": strategy_result.win_rate * 100,
                    "sharpe": strategy_result.sharpe,
                })

    results = pd.DataFrame.from_records(records)
    results.attrs["model_parameters"] = model_parameters or {}
    return results
