"""
Zephyr – Tab 3: AI Forecast
Forecast chart, horizon, selected model, latest observed timestamp and limitations.
"""

from __future__ import annotations

import hashlib
import json
import platform
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import sklearn

from data.fetch import fetch_ohlcv, fetch_latest_quote
from data.preprocess import clean_ohlcv, handle_missing_values
from data.features import (
    add_technical_features,
    create_supervised_dataset,
    get_feature_columns,
)
from models.ml_models import get_ml_model, ML_MODEL_MAP
from models.baselines import NaiveLastClose, NaiveLastReturn
from models.train_eval import chronological_split, evaluate_regression
from models.persistence import save_model, load_model, model_exists
from models.uncertainty import (
    conformal_half_width,
    interval_coverage,
    prediction_interval,
)
from config import (
    DISCLAIMER,
    BASELINE_MODELS,
    DEFAULT_ML_MODEL,
    FORECAST_INTERVAL_LEVELS,
    DEFAULT_INTERVAL_LEVEL,
)


def _model_artifact_name(model_name: str, horizon: int, start_date, end_date) -> str:
    identity = json.dumps(
        [
            model_name,
            horizon,
            str(start_date) if start_date else None,
            str(end_date) if end_date else None,
        ],
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"{model_name}_{horizon}_{digest}"


def _split_calibration_and_evaluation(X, y, horizon: int):
    """Split the chronological holdout into disjoint calibration/evaluation sets."""
    X_calibration, X_eval, y_calibration, y_eval = chronological_split(
        X, y, test_size=0.5, gap=horizon
    )
    if X_calibration.empty or X_eval.empty:
        return None
    return X_calibration, X_eval, y_calibration, y_eval


def _forecast_anchor(df: pd.DataFrame) -> tuple[float, Any]:
    """Return the close and timestamp for the latest row used as model input."""
    if df.empty or "Close" not in df:
        raise ValueError("forecast data must contain at least one Close observation")
    anchor_price = float(df["Close"].iloc[-1])
    if not np.isfinite(anchor_price) or anchor_price <= 0:
        raise ValueError("forecast anchor price must be finite and greater than zero")
    return anchor_price, df.index[-1]


def _training_fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    digest = hashlib.sha256()
    schema = {
        "columns": list(X.columns),
        "dtypes": [str(dtype) for dtype in X.dtypes],
        "target_name": y.name,
    }
    digest.update(json.dumps(schema, sort_keys=True, default=str).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _model_cache_metadata(
    model_name: str,
    horizon: int,
    start_date,
    end_date,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:
    parameters = model.get_params(deep=True)
    return {
        "model_name": model_name,
        "horizon": horizon,
        "start_date": str(start_date) if start_date else None,
        "end_date": str(end_date) if end_date else None,
        "training_fingerprint": _training_fingerprint(X_train, y_train),
        "model_parameters": json.loads(
            json.dumps(parameters, sort_keys=True, default=str)
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }


def render_ai_forecast(filters: Dict[str, Any]) -> None:
    st.header("3. AI Forecast")
    st.caption("Single-model forecast for the selected trading-day horizon")

    ticker = filters.get("ticker")
    start_date = filters.get("start_date")
    end_date = filters.get("end_date")
    horizon = filters.get("horizon", 1)
    selected_model = filters.get("model", DEFAULT_ML_MODEL)

    if not ticker:
        st.warning("Please select a ticker from the sidebar.")
        return

    # ------------------------------------------------------------------
    # Latest quote for context
    # ------------------------------------------------------------------
    quote = fetch_latest_quote(ticker)
    last_price = quote.get("price")
    last_ts = quote.get("timestamp")
    stale = quote.get("stale", False)

    col1, col2, col3 = st.columns(3)
    col1.metric("Selected Model", selected_model)
    col2.metric("Forecast Horizon", f"{horizon} day(s)")
    col3.metric(
        "Current Quote (context)",
        f"{last_price:,.2f}" if last_price else "N/A",
        help=(
            f"Current quote timestamp: {last_ts}. Forecast values are anchored "
            "to the last close in the selected historical data."
            if last_ts
            else "Current quote is separate from the historical forecast anchor."
        ),
    )

    interval_level = st.select_slider(
        "Prediction interval level",
        options=FORECAST_INTERVAL_LEVELS,
        value=DEFAULT_INTERVAL_LEVEL,
        format_func=lambda v: f"{int(v * 100)}%",
        help="Split-conformal interval calibrated on an earlier holdout partition",
    )

    if stale:
        st.warning("⚠️ Latest data appears stale. Forecasts are based on the most recent available observation.")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    with st.spinner("Preparing forecast data..."):
        raw = fetch_ohlcv(
            tickers=ticker,
            start=str(start_date) if start_date else None,
            end=str(end_date) if end_date else None,
            period="2y",
        )
        if ticker not in raw or raw[ticker].empty:
            st.error(f"No data available for {ticker}")
            return

        df = clean_ohlcv(raw[ticker])
        df = handle_missing_values(df, method="ffill")
        df = add_technical_features(df, dropna=True)

    if df.empty:
        st.error("No usable data after feature engineering.")
        return

    X, y = create_supervised_dataset(
        df, target_col="target_return_1d", horizon=horizon
    )
    X_train, X_test, y_train, y_test = chronological_split(
        X, y, test_size=0.2, gap=horizon
    )
    calibration_split = _split_calibration_and_evaluation(X_test, y_test, horizon)
    if calibration_split is None:
        st.error("Not enough holdout data for separate calibration and evaluation sets.")
        return
    X_calibration, X_eval, y_calibration, y_eval = calibration_split
    latest_features = df[get_feature_columns(df)].iloc[[-1]]
    anchor_price, anchor_timestamp = _forecast_anchor(df)

    # ------------------------------------------------------------------
    # Train selected model
    # ------------------------------------------------------------------
    if st.button("Generate Forecast", type="primary"):
        with st.spinner(f"Training {selected_model} and generating forecast..."):
            try:
                if selected_model in BASELINE_MODELS:
                    if selected_model == "NaiveLastClose":
                        model = NaiveLastClose()
                    else:
                        model = NaiveLastReturn(horizon=horizon)
                    model.fit(X_train, y_train)
                    calibration_preds = model.predict(X_calibration)
                    eval_preds = model.predict(X_eval)
                    point_forecast_return = float(model.predict(latest_features)[0])

                elif selected_model in ML_MODEL_MAP:
                    artifact_name = _model_artifact_name(
                        selected_model, horizon, start_date, end_date
                    )
                    model = get_ml_model(selected_model, scale=True)
                    metadata = _model_cache_metadata(
                        selected_model, horizon, start_date, end_date,
                        model, X_train, y_train,
                    )
                    if model_exists(artifact_name, ticker, metadata):
                        model = load_model(artifact_name, ticker, metadata)
                    else:
                        model.fit(X_train, y_train)
                        save_model(model, artifact_name, ticker, metadata)
                    calibration_preds = model.predict(X_calibration)
                    eval_preds = model.predict(X_eval)
                    point_forecast_return = float(model.predict(latest_features)[0])

                else:
                    fallback_model = "HistGradientBoosting"
                    st.warning(
                        f"Deep-learning model **{selected_model}** is best explored in the "
                        f"Neural Networks tab. Falling back to {fallback_model} for this view."
                    )
                    artifact_name = _model_artifact_name(
                        fallback_model, horizon, start_date, end_date
                    )
                    model = get_ml_model(fallback_model, scale=True)
                    metadata = _model_cache_metadata(
                        fallback_model, horizon, start_date, end_date,
                        model, X_train, y_train,
                    )
                    if model_exists(artifact_name, ticker, metadata):
                        model = load_model(artifact_name, ticker, metadata)
                    else:
                        model.fit(X_train, y_train)
                        save_model(model, artifact_name, ticker, metadata)
                    calibration_preds = model.predict(X_calibration)
                    eval_preds = model.predict(X_eval)
                    point_forecast_return = float(model.predict(latest_features)[0])

                metrics = evaluate_regression(y_eval, eval_preds)

                # Calibrate on an earlier split and report coverage on later data.
                q_half = conformal_half_width(
                    y_calibration, calibration_preds, alpha=1 - interval_level
                )
                coverage = interval_coverage(y_eval, eval_preds, q_half)

            except Exception as e:
                st.error(f"Forecast generation failed: {e}")
                return

        # ------------------------------------------------------------------
        # Results
        # ------------------------------------------------------------------
        st.subheader("Evaluation-Set Performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{metrics['MAE']:.6f}")
        m2.metric("RMSE", f"{metrics['RMSE']:.6f}")
        m3.metric("Directional Accuracy", f"{metrics['DirectionalAccuracy']:.1f}%")

        # Interval evaluation summary
        st.subheader("Prediction Interval Evaluation")
        c1, c2 = st.columns(2)
        c1.metric(
            f"{int(interval_level * 100)}% Interval Half-Width",
            f"{q_half*100:.3f}%",
            help="Point forecast +/- this half-width forms the interval",
        )
        c2.metric(
            "Empirical Coverage",
            f"{coverage:.1f}%",
            help="Share of later evaluation points inside the calibrated interval",
        )

        # Point forecast interpretation
        st.subheader(f"{horizon}-Trading-Day Forecast")
        lo_ret, hi_ret = prediction_interval(point_forecast_return, q_half)
        if anchor_price:
            lo_price = anchor_price * (1 + lo_ret)
            hi_price = anchor_price * (1 + hi_ret)
            expected_price = anchor_price * (1 + point_forecast_return)
            st.caption(
                f"Historical forecast anchor: {anchor_price:,.2f} at "
                f"{anchor_timestamp}. This is the close corresponding to the "
                "latest model input; it is not the current quote."
            )
            st.metric(
                "Expected Return",
                f"{point_forecast_return*100:+.3f}%",
                help=f"{int(interval_level * 100)}% interval: "
                f"[{lo_ret*100:+.3f}%, {hi_ret*100:+.3f}%]",
            )
            st.metric(
                "Implied Price from Historical Anchor (approx)",
                f"{expected_price:,.2f}",
                help=f"{int(interval_level * 100)}% interval: "
                f"[{lo_price:,.2f}, {hi_price:,.2f}] – illustrative only",
            )
        else:
            st.metric(
                "Predicted Return",
                f"{point_forecast_return*100:+.3f}%",
                help=f"{int(interval_level * 100)}% interval: "
                f"[{lo_ret*100:+.3f}%, {hi_ret*100:+.3f}%]",
            )

        # Forecast vs actual on the later evaluation period, with calibration band.
        st.subheader("Forecast vs Actual (Evaluation Period)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_eval.index,
            y=y_eval.values,
            mode="lines",
            name="Actual Return",
            line=dict(color="black"),
        ))
        fig.add_trace(go.Scatter(
            x=y_eval.index,
            y=eval_preds + q_half,
            mode="lines",
            name=f"Upper ({int(interval_level*100)}%)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=y_eval.index,
            y=eval_preds - q_half,
            mode="lines",
            name=f"Lower ({int(interval_level*100)}%)",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(255,165,0,0.18)",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=y_eval.index,
            y=eval_preds,
            mode="lines",
            name="Predicted Return",
            line=dict(color="orange"),
        ))
        fig.update_layout(
            title=f"{selected_model} – {horizon}-Trading-Day Evaluation Set",
            xaxis_title="Forecast origin",
            yaxis_title=f"{horizon}-day cumulative return",
            height=400,
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Limitations box
        st.info(
            """
            **Limitations & Notes**
            - Forecasts are for educational purposes only and are **not financial advice**.
            - Models use only information available at prediction time (no future leakage).
            - Short-horizon forecasts are noisy; directional accuracy is often close to chance.
            - Prediction intervals are calibrated on an earlier holdout split and evaluated
              on a separate later split; coverage can degrade under regime change.
            - Market regime changes, news events and liquidity can invalidate historical patterns.
            - Always combine quantitative signals with fundamental and risk analysis.
            """
        )

    else:
        st.info("Click **Generate Forecast** to train the selected model and produce a prediction.")

    st.markdown("---")
    st.caption(DISCLAIMER)