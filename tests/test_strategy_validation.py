import numpy as np
import pandas as pd
import pytest

from models.backtest import BacktestConfig
from models.strategy_validation import threshold_scenarios, walk_forward_backtest


def _strategy_inputs(rows=90):
    index = pd.date_range("2024-01-01", periods=rows, freq="B")
    returns = np.where(np.arange(rows) % 3 == 0, 0.015, -0.006)
    X = pd.DataFrame({"return_1d": returns}, index=index)
    y = pd.Series(np.roll(returns, -1), index=index, name="target_return")
    y.iloc[-1] = 0.0
    prices = pd.Series(100 * np.cumprod(1 + returns), index=index, name="Close")
    return X, y, prices


def test_threshold_scenarios_include_selected_value_and_nearby_values():
    values = threshold_scenarios(0.01)

    assert values == pytest.approx((0.0075, 0.01, 0.0125))


def test_walk_forward_backtest_uses_purged_folds_and_returns_sensitivity_rows():
    X, y, prices = _strategy_inputs()

    results = walk_forward_backtest(
        X,
        y,
        prices,
        model_name="NaiveLastReturn",
        config=BacktestConfig(transaction_cost_bps=2, slippage_bps=1),
        n_splits=4,
        horizon=2,
        signal_threshold=0.001,
        cost_multipliers=(1, 2),
    )

    assert len(results) == 4 * 3 * 2
    assert set(results["fold"]) == {1, 2, 3, 4}
    assert set(results["signal_threshold"]) == {0.0, 0.001, 0.002}
    assert set(results["cost_multiplier"]) == {1.0, 2.0}
    first_fold = results[results["fold"] == 1].iloc[0]
    assert X.index.get_loc(pd.Timestamp(first_fold["test_start"])) - X.index.get_loc(
        pd.Timestamp(first_fold["train_end"])
    ) == 3
    assert {
        "strategy_return_pct",
        "benchmark_return_pct",
        "excess_return_pct_points",
        "max_drawdown_pct",
    } <= set(results.columns)
    assert results.attrs["model_parameters"]["horizon"] == 2


def test_walk_forward_cost_sensitivity_does_not_improve_same_fold_return():
    X, y, prices = _strategy_inputs()

    results = walk_forward_backtest(
        X,
        y,
        prices,
        model_name="NaiveLastReturn",
        config=BacktestConfig(transaction_cost_bps=10, slippage_bps=5),
        n_splits=3,
        signal_threshold=0,
        thresholds=(0,),
        cost_multipliers=(1, 2, 3),
    )

    for _, fold in results.groupby("fold"):
        ordered = fold.sort_values("cost_multiplier")["strategy_return_pct"].to_numpy()
        assert np.all(np.diff(ordered) <= 1e-10)


@pytest.mark.parametrize(
    ("X_index", "y_index", "prices_index"),
    [
        (
            pd.date_range("2024-01-01", periods=20),
            pd.date_range("2024-01-02", periods=20),
            pd.date_range("2024-01-01", periods=20),
        ),
    ],
)
def test_walk_forward_rejects_misaligned_dates(X_index, y_index, prices_index):
    X = pd.DataFrame({"return_1d": np.zeros(len(X_index))}, index=X_index)
    y = pd.Series(np.zeros(len(y_index)), index=y_index)
    prices = pd.Series(np.full(len(prices_index), 100.0), index=prices_index)

    with pytest.raises(ValueError, match="identical indexes"):
        walk_forward_backtest(X, y, prices, model_name="NaiveLastClose", n_splits=2)
