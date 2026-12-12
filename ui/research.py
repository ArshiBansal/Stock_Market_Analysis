"""
Zephyr – Tab: Research
Explainability, hyperparameter tuning, backtesting, and the experiment registry.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data.features import create_supervised_dataset, load_featured_prices
from models.train_eval import chronological_split
from models.ml_models import ML_MODEL_MAP
from models.explainability import explain, local_contributions, _has_shap
from models.tuning import tune_model
from models.backtest import BacktestConfig
from models.strategy_validation import threshold_scenarios, walk_forward_backtest
from models.registry import (
    log_experiment,
    load_experiments,
    clear_experiments,
    dataframe_fingerprint,
    runtime_metadata,
    save_data_snapshot,
    serialize_experiment_report,
    summarize_experiments,
)
from ui._common import render_segmented
from config import (
    RESEARCH_SECTIONS,
    EXPLAIN_METHODS,
    PERMUTATION_REPEATS,
    TUNING_N_ITER,
    TUNING_CV_SPLITS,
    PARAM_GRIDS,
    BACKTEST_DEFAULTS,
    DEFAULT_SIGNAL_THRESHOLD,
    BASELINE_MODELS,
    DEFAULT_ML_MODEL,
    DISCLAIMER,
)


def _load_featured(ticker: str, start_date, end_date):
    return load_featured_prices(
        ticker,
        start=str(start_date) if start_date else None,
        end=str(end_date) if end_date else None,
    )


def render_research(filters: Dict[str, Any]) -> None:
    st.header("5. Research")
    st.caption("Explainability, hyperparameter tuning, backtesting, and experiment registry")

    ticker = filters.get("ticker")
    start_date = filters.get("start_date")
    end_date = filters.get("end_date")
    horizon = filters.get("horizon", 1)

    section = render_segmented(RESEARCH_SECTIONS, default="Explainability")

    if section == "Explainability":
        _render_explainability(ticker, start_date, end_date, horizon)
    elif section == "Hyperparameter Tuning":
        _render_tuning(ticker, start_date, end_date, horizon)
    elif section == "Backtest":
        _render_backtest(ticker, start_date, end_date, horizon)
    else:
        _render_experiments()

    st.markdown("---")
    st.caption(DISCLAIMER)


# ----------------------------------------------------------------------
# Explainability
# ----------------------------------------------------------------------
def _render_explainability(ticker: str, start_date, end_date, horizon: int) -> None:
    if not ticker:
        st.warning("Please select a ticker from the sidebar.")
        return

    st.write("Global feature importance for a trained model.")
    if not _has_shap():
        st.info("SHAP is not installed; only permutation importance is available. Install with `pip install shap`.")

    c1, c2 = st.columns(2)
    with c1:
        model_name = st.selectbox(
            "Model",
            options=list(ML_MODEL_MAP.keys()),
            index=(
                list(ML_MODEL_MAP.keys()).index(DEFAULT_ML_MODEL)
                if DEFAULT_ML_MODEL in ML_MODEL_MAP
                else 0
            ),
        )
    with c2:
        method = st.selectbox("Method", options=["auto", *EXPLAIN_METHODS], index=0)

    if not st.button("Explain Model", type="primary"):
        st.info("Select a model and click **Explain Model**.")
        return

    with st.spinner(f"Training {model_name} and computing importance..."):
        df = _load_featured(ticker, start_date, end_date)
        if df is None or df.empty:
            st.error(f"No data available for {ticker}")
            return

        X, y = create_supervised_dataset(df, target_col="target_return_1d", horizon=horizon)
        X_train, X_test, y_train, y_test = chronological_split(X, y, test_size=0.2, gap=horizon)

        from models.ml_models import get_ml_model
        model = get_ml_model(model_name, scale=True)
        model.fit(X_train, y_train)

        result = explain(model, X_test, y_test, method=method, n_repeats=PERMUTATION_REPEATS)

    st.subheader(f"{result['method'].title()} Feature Importance")
    if result.get("note"):
        st.info(result["note"])

    importance = result["importance"]
    if importance is None or importance.empty:
        st.warning("No importance values were returned.")
        return

    top = importance.head(20)

    if result["method"] == "shap":
        fig = px.bar(
            top.iloc[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Mean |SHAP| (global importance)",
            template="plotly_white",
        )
        x_label = "Mean |SHAP|"
    else:
        fig = px.bar(
            top.iloc[::-1],
            x="mean",
            y="feature",
            orientation="h",
            title="Permutation importance (Δ MAE when shuffled)",
            template="plotly_white",
            error_x="std" if "std" in top.columns else None,
        )
        x_label = "Importance"

    fig.update_layout(height=520, xaxis_title=x_label)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(top, use_container_width=True)

    # Local contribution for the latest row (SHAP only)
    if result["method"] == "shap":
        try:
            latest = X_test.iloc[[-1]]
            contrib = local_contributions(model, latest)
            if contrib is not None and not contrib.empty:
                st.subheader("Latest Observation – Local Contributions")
                contrib_sorted = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
                fig_local = px.bar(
                    contrib_sorted,
                    title="Feature contribution to the latest prediction",
                    template="plotly_white",
                )
                fig_local.update_layout(height=420)
                st.plotly_chart(fig_local, use_container_width=True)
        except Exception as e:  # noqa: BLE001
            st.caption(f"Local explanation unavailable: {e}")


# ----------------------------------------------------------------------
# Hyperparameter tuning
# ----------------------------------------------------------------------
def _render_tuning(ticker: str, start_date, end_date, horizon: int) -> None:
    if not ticker:
        st.warning("Please select a ticker from the sidebar.")
        return

    tunable = [m for m in ML_MODEL_MAP.keys() if m in PARAM_GRIDS]
    if not tunable:
        st.info("No tunable models are available.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        model_name = st.selectbox("Model to tune", options=tunable, index=0)
    with c2:
        n_iter = st.slider("Search iterations", min_value=5, max_value=40, value=TUNING_N_ITER, step=5)
    with c3:
        cv_splits = st.slider("CV folds", min_value=2, max_value=8, value=TUNING_CV_SPLITS, step=1)

    if not st.button("Run Tuning", type="primary"):
        st.info("Configure the search and click **Run Tuning**.")
        return

    with st.spinner(f"Running randomized search for {model_name} (this may take a while)..."):
        df = _load_featured(ticker, start_date, end_date)
        if df is None or df.empty:
            st.error(f"No data available for {ticker}")
            return

        X, y = create_supervised_dataset(df, target_col="target_return_1d", horizon=horizon)

        try:
            result = tune_model(
                X, y,
                model_name=model_name,
                param_distributions=PARAM_GRIDS[model_name],
                n_iter=n_iter,
                cv_splits=cv_splits,
                horizon=horizon,
            )
        except ValueError as e:
            st.error(f"Tuning failed: {e}")
            return

    st.subheader("Best Parameters")
    st.json(result["best_params"])
    st.metric("Best CV MAE", f"{result['best_score']:.6f}")

    st.subheader("Top Search Results")
    cv_df = result["cv_results"].copy()
    if "mean_test_score" in cv_df.columns:
        cv_df = cv_df.sort_values("mean_test_score", ascending=False)
        cv_df["mean_test_score"] = -cv_df["mean_test_score"]  # show as MAE
        cv_df = cv_df.rename(columns={"mean_test_score": "MAE", "std_test_score": "MAE_std"})
    st.dataframe(cv_df.head(15), use_container_width=True)


# ----------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------
def _render_backtest(ticker: str, start_date, end_date, horizon: int) -> None:
    if not ticker:
        st.warning("Please select a ticker from the sidebar.")
        return

    st.caption(
        "Evaluate predicted signals over expanding chronological folds. Each fold "
        "is kept separate, and local threshold/cost scenarios reuse that fold's predictions."
    )

    c1, c2 = st.columns(2)
    with c1:
        model_name = st.selectbox(
            "Signal model",
            options=BASELINE_MODELS + list(ML_MODEL_MAP.keys()),
            index=0,
        )
    with c2:
        signal_threshold = st.number_input(
            "Signal threshold (return)",
            min_value=0.0,
            max_value=0.05,
            value=DEFAULT_SIGNAL_THRESHOLD,
            step=0.001,
            format="%.3f",
            help="Predictions above +threshold -> long, below -threshold -> short, else flat",
        )

    c3, c4, c5 = st.columns(3)
    with c3:
        stride_mode = st.checkbox(
            "Non-overlapping signals (stride = horizon)",
            value=False,
            help="Uses every horizon-th forecast and holds its signal for the full horizon.",
        )
    with c4:
        n_splits = st.slider("Walk-forward folds", min_value=3, max_value=8, value=5)
    with c5:
        initial_capital = st.number_input(
            "Initial capital",
            min_value=1000.0,
            value=BACKTEST_DEFAULTS["initial_capital"],
            step=1000.0,
        )

    c5, c6, c7 = st.columns(3)
    with c5:
        transaction_cost_bps = st.number_input(
            "Transaction cost (bps/side)",
            min_value=0.0,
            value=BACKTEST_DEFAULTS["transaction_cost_bps"],
            step=0.5,
        )
    with c6:
        slippage_bps = st.number_input(
            "Slippage (bps/side)",
            min_value=0.0,
            value=BACKTEST_DEFAULTS["slippage_bps"],
            step=0.1,
        )
    with c7:
        stop_loss_pct = st.number_input(
            "Stop loss (%, 0 = off)",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=1.0,
        )
    stop_loss = -(stop_loss_pct / 100.0) if stop_loss_pct > 0 else None

    if not st.button("Run Walk-Forward Backtest", type="primary"):
        st.info("Configure the strategy and click **Run Walk-Forward Backtest**.")
        return

    with st.spinner(f"Training {model_name} across {n_splits} walk-forward folds..."):
        df = _load_featured(ticker, start_date, end_date)
        if df is None or df.empty:
            st.error(f"No data available for {ticker}")
            return

        X, y = create_supervised_dataset(df, target_col="target_return_1d", horizon=horizon)
        prices = df.loc[X.index, "Close"]

        config = BacktestConfig(
            initial_capital=initial_capital,
            position_size=BACKTEST_DEFAULTS["position_size"],
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            stop_loss=stop_loss,
        )
        try:
            results = walk_forward_backtest(
                X,
                y,
                prices,
                model_name=model_name,
                config=config,
                n_splits=n_splits,
                horizon=horizon,
                signal_threshold=signal_threshold,
                thresholds=threshold_scenarios(signal_threshold),
                cost_multipliers=(1.0, 2.0, 3.0),
                stride=horizon if stride_mode else 1,
            )
        except (ImportError, ValueError) as error:
            st.error(f"Walk-forward evaluation could not run: {error}")
            return

    st.subheader("Walk-Forward Results")
    st.caption(
        "Each row is a separate out-of-sample fold. The fold range describes observed "
        "variation, not a statistical confidence interval. Signals execute at the next "
        "observed close; final unexecutable signals are ignored. Short positions omit "
        "borrow fees, locate requirements, margin calls, and liquidity constraints."
    )

    base_results = results[
        (results["signal_threshold"] == float(signal_threshold))
        & (results["cost_multiplier"] == 1.0)
    ].sort_values("fold")
    if base_results.empty:
        st.error("The selected threshold did not produce a walk-forward result.")
        return

    strategy_returns = base_results["strategy_return_pct"]
    mean_strategy = float(strategy_returns.mean())
    mean_benchmark = float(base_results["benchmark_return_pct"].mean())
    mean_excess = float(base_results["excess_return_pct_points"].mean())
    worst_drawdown = float(base_results["max_drawdown_pct"].min())
    mean_col, benchmark_col, excess_col, drawdown_col = st.columns(4)
    mean_col.metric("Mean Fold Return", f"{mean_strategy:+.2f}%")
    benchmark_col.metric("Mean Benchmark Return", f"{mean_benchmark:+.2f}%")
    excess_col.metric("Mean Fold Excess", f"{mean_excess:+.2f} pp")
    drawdown_col.metric("Worst Fold Drawdown", f"{worst_drawdown:.2f}%")
    st.caption(
        f"Base-scenario strategy returns ranged from {strategy_returns.min():+.2f}% "
        f"to {strategy_returns.max():+.2f}% across {len(base_results)} folds."
    )

    plot_results = results.copy()
    plot_results["cost_scenario"] = plot_results["cost_multiplier"].map(
        lambda value: f"{value:g}×"
    )
    plot_results["threshold_scenario"] = plot_results["signal_threshold"].map(
        lambda value: f"{value:.4f}"
    )
    fig = px.line(
        plot_results,
        x="fold",
        y="excess_return_pct_points",
        color="cost_scenario",
        line_dash="threshold_scenario",
        markers=True,
        title="Walk-forward excess return by fold and sensitivity scenario",
        labels={
            "fold": "Out-of-sample fold",
            "excess_return_pct_points": "Strategy minus benchmark (pp)",
            "cost_scenario": "Cost multiplier",
            "threshold_scenario": "Signal threshold",
        },
        template="plotly_white",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    display_columns = [
        "fold", "train_start", "train_end", "test_start", "test_end",
        "signal_threshold", "cost_multiplier", "strategy_return_pct",
        "benchmark_return_pct", "excess_return_pct_points", "max_drawdown_pct",
        "trades", "sharpe",
    ]
    st.dataframe(
        results[display_columns].style.format({
            "signal_threshold": "{:.4f}",
            "cost_multiplier": "{:.1f}×",
            "strategy_return_pct": "{:+.2f}%",
            "benchmark_return_pct": "{:+.2f}%",
            "excess_return_pct_points": "{:+.2f} pp",
            "max_drawdown_pct": "{:.2f}%",
            "sharpe": "{:.2f}",
        }),
        use_container_width=True,
    )

    should_record = st.checkbox("Record this run to the experiment registry", value=True)
    provenance = df.attrs.get("data_provenance", {})
    fingerprint = dataframe_fingerprint(df)
    snapshot = None
    run_id = None
    report_created_at = datetime.now(timezone.utc).isoformat()
    sensitivity_rows = results.to_dict(orient="records")
    base_rows = base_results.to_dict(orient="records")
    report_metrics = {
        "mean_fold_strategy_return_pct": mean_strategy,
        "mean_fold_benchmark_return_pct": mean_benchmark,
        "mean_fold_excess_pct_points": mean_excess,
        "worst_fold_drawdown_pct": worst_drawdown,
        "strategy_fold_return_min_pct": float(strategy_returns.min()),
        "strategy_fold_return_max_pct": float(strategy_returns.max()),
        "fold_count": len(base_results),
    }
    settings = {
        "validation": "expanding_window_walk_forward",
        "n_splits": n_splits,
        "horizon": horizon,
        "gap": horizon,
        "signal_threshold": signal_threshold,
        "threshold_scenarios": list(threshold_scenarios(signal_threshold)),
        "cost_multipliers": [1.0, 2.0, 3.0],
        "stride": horizon if stride_mode else 1,
        "fill_convention": "next_observed_close",
        "initial_capital": initial_capital,
        "position_size": config.position_size,
        "transaction_cost_bps_per_side": transaction_cost_bps,
        "slippage_bps_per_side": slippage_bps,
        "stop_loss": stop_loss,
        "benchmark": "cost_matched_long_only_buy_and_hold",
        "model_parameters": results.attrs.get("model_parameters", {}),
    }
    if should_record:
        snapshot = save_data_snapshot(df)
        fingerprint = snapshot["data_sha256"]
        run_id = log_experiment({
            "category": "walk_forward_backtest",
            "ticker": ticker,
            "horizon": horizon,
            "model": model_name,
            **report_metrics,
            "run_metadata": {
                "data": {
                    **provenance,
                    "requested_start": str(start_date) if start_date else None,
                    "requested_end": str(end_date) if end_date else None,
                    "observed_start": df.index.min().isoformat(),
                    "observed_end": df.index.max().isoformat(),
                    "processed_rows": len(df),
                    "evaluation_start": base_results["test_start"].min(),
                    "evaluation_end": base_results["test_end"].max(),
                    "dataset_fingerprint": fingerprint,
                    "snapshot_stage": "cleaned_and_feature_engineered",
                    "snapshot": snapshot,
                },
                "settings": settings,
                "base_scenario_fold_results": base_rows,
                "sensitivity_results": sensitivity_rows,
            },
        })
        st.success(f"Recorded run `{run_id[:8]}`.")

    report = {
        "report_version": 1,
        "created_at": report_created_at,
        "run_id": run_id,
        "recorded_in_registry": should_record,
        "ticker": ticker,
        "model": model_name,
        "runtime": runtime_metadata(),
        "metrics": report_metrics,
        "settings": settings,
        "data": {
            **provenance,
            "fingerprint_algorithm": "SHA-256 of canonical uncompressed CSV",
            "dataset_fingerprint": fingerprint,
            "snapshot": snapshot,
        },
        "base_scenario_folds": base_rows,
        "sensitivity_results": sensitivity_rows,
    }
    st.download_button(
        "Download experiment report (JSON)",
        data=serialize_experiment_report(report),
        file_name=f"{ticker}_walk_forward_report.json",
        mime="application/json",
    )
    if not should_record:
        st.caption("The report includes a dataset fingerprint, but this run's snapshot was not retained.")


# ----------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------
def _render_experiments() -> None:
    st.write("Browse and compare previously recorded experiment runs.")

    df = load_experiments()
    if df.empty:
        st.info("No experiments recorded yet. Run and record a backtest.")
        return

    tickers = sorted([t for t in df["ticker"].dropna().unique()]) if "ticker" in df.columns else []
    models = sorted([m for m in df["model"].dropna().unique()]) if "model" in df.columns else []

    c1, c2 = st.columns(2)
    with c1:
        ticker_filter = st.selectbox("Filter by ticker", options=["All"] + tickers, index=0)
    with c2:
        model_filter = st.selectbox("Filter by model", options=["All"] + models, index=0)

    filtered = summarize_experiments(df, {
        "ticker": ticker_filter,
        "model": model_filter,
    })

    st.dataframe(filtered, use_container_width=True)

    # Compare MAE across runs when available
    if "MAE" in filtered.columns and filtered["MAE"].notna().any():
        mae_df = filtered.dropna(subset=["MAE"]).copy()
        if not mae_df.empty:
            mae_df["label"] = mae_df.get("model", pd.Series(range(len(mae_df)))).astype(str) + " (" + mae_df.get(
                "ticker", pd.Series([""] * len(mae_df))
            ).astype(str) + ")"
            fig = px.bar(
                mae_df.sort_values("MAE"),
                x="label",
                y="MAE",
                title="MAE by recorded run (lower is better)",
                template="plotly_white",
            )
            fig.update_layout(height=380, xaxis_title="Run")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.caption("Clearing also removes dataset snapshots attached to these registry records.")
    if st.button("Clear experiment registry and snapshots", type="secondary"):
        removed = clear_experiments()
        st.success(f"Cleared {removed} record(s) and their data snapshots.")
        st.rerun()