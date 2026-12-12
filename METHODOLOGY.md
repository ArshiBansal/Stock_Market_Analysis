<div align="center">

<img src="assets/architecture-banner.svg" alt="Zephyr - a transparent approach to stock forecasting experiments" width="100%">

### A forecast is the last step, not the first.

*This document follows one research session from market observation to model evaluation, and records the assumptions along the way.*

</div>

<div align="center">

**OBSERVE**　→　**PREPARE**　→　**ENGINEER**　→　**TEST**　→　**INTERPRET**

</div>

> **Scope:** Zephyr is an educational forecasting and analysis project. Its results are exploratory and are **not financial advice** or a recommendation to buy or sell a security.

## 01 · Begin with an observation

A research session starts with a configured ticker and date range selected in the Streamlit sidebar. The app retrieves quotes or historical OHLCV data through `yfinance`, which accesses Yahoo Finance.

OHLCV means **open, high, low, close, and volume**. Observations are requested as daily history by the dashboard. The source is external: symbols, coverage, timestamps, adjustment behavior, availability, and delays are governed by Yahoo Finance and can change.

The configured ticker universe contains selected listings in the United States, United Kingdom, Europe, and Australia. It is a sample universe rather than an exhaustive market index.

The fetch layer stores the provider, adapter, retrieval timestamp, interval, adjustment flag, and requested date window with each OHLCV frame. The Overview exposes this provenance with the selected missing-value policy; recorded walk-forward experiments also retain a raw quality summary and the processed-data fingerprint.

## 02 · Inspect and prepare the record

Before creating model inputs, the data utilities:

1. Standardize the time index, sort observations chronologically, and keep the last row for duplicate timestamps.
2. Convert available OHLCV fields to numeric values and remove rows with non-positive OHLC prices.
3. Apply a missing-data policy where the calling screen requests it. Most model screens use limited forward fill; the Overview's Data & Features section exposes forward-fill, drop, and no-fill choices.
4. Report basic data quality, including row count, date span, and missing-cell percentage.

Cleaning choices affect the resulting sample. In particular, forward filling carries an earlier observation into a later missing value; it does not reconstruct the unobserved market event. Inspect the Overview's Data & Features view and quality summary before interpreting a model result.

## 03 · Turn history into features

The feature pipeline computes numeric indicators from observed OHLCV columns. Configured rolling windows are 5, 10, 20, and 50 observations for moving averages; default volatility and momentum windows are 20 and 10 observations.

| Feature family | Examples implemented in `data/features.py` |
|---|---|
| Returns | One-period percentage return and log return |
| Return history | Lagged one-period returns at lags 1, 2, 3, and 5 |
| Trend | Simple and exponential moving averages; normalized distance from simple moving averages |
| Volatility | Rolling standard deviation of returns and annualized volatility using √252 |
| Momentum | Close-to-close change over the configured momentum window |
| Candle shape | Daily range, body, upper shadow, and lower shadow |
| Volume | One-period volume change, a 20-period volume average, and volume ratio |
| Longer range | Rolling high/low and distance from those levels when sufficient history is present |

### Define the prediction target

The primary supervised-learning target is the **cumulative close-to-close return over the selected 1-, 3-, or 5-trading-day horizon**:

```text
target_return_h[t] = Close[t + h] / Close[t] - 1
```

The feature row at time *t* is paired with the close-to-close return at the selected horizon. Rows without enough future observations are excluded from supervised evaluation, while the newest complete feature row remains available for inference.

The feature selector excludes raw OHLCV columns, ticker and region metadata, and target columns. Rolling operations are computed over the ordered history; initial rows that lack the required history are removed when `dropna=True`.

> **No-lookahead intention:** the feature pipeline uses historical rolling and lagged values, and shifts the prediction target forward. This is a design constraint, not proof that every user-selected range or upstream data condition is free of every possible form of leakage.

## 04 · Establish a time-aware test

For the standard comparison, the dataset is split **without shuffling**: the first 80% of observations form the training set and the final 20% form the holdout. A gap equal to the selected forecast horizon separates the partitions, preventing training labels from overlapping the test period. The Performance Metrics screen allows a test fraction between 10% and 40%.

The Research backtest uses scikit-learn `TimeSeriesSplit` with five expanding folds by default and the same horizon-sized gap. It refits the chosen model on each training window, then evaluates only the later fold. Feature rows, labels, and prices must have identical chronological indexes. Model tuning is not run inside this evaluator; do not select a model or threshold by repeatedly inspecting the same reported folds and then treat them as untouched test data.

### Neural-network sequence preparation

The Neural Networks screen splits the feature rows chronologically, standardizes features with a `StandardScaler` fitted on the training partition, then forms rolling sequences. It offers LSTM and GRU, a sequence length from 10 to 60 observations, and 10 to 100 training epochs. Training reserves the last 15% of the training sequences for validation and uses early stopping with restored best weights.

For sequence models, the test sequences are formed from the test partition itself. The first `sequence length` test observations are therefore consumed as sequence context rather than scored as prediction targets. The effective number of scored test predictions is smaller than the raw holdout.

## 05 · Compare model families

Experiments can compare simple references, classical regressors, Prophet, and sequence models on return targets:

| Family | Available models | What the comparison tells you |
|---|---|---|
| Baseline | `NaiveLastClose`, `NaiveLastReturn` | How a simple reference performs on the same split |
| Classical machine learning | `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `XGBoost`, `LightGBM`, `Prophet` | How tree-based and structural regressors fit the engineered features |
| Deep learning | `LSTM`, `GRU` | How sequence models perform on ordered feature windows |

`XGBoost`, `LightGBM`, `Prophet`, TensorFlow, and SHAP are optional integrations listed in `requirements-optional.txt`, separate from the core `requirements.txt`. If an optional library is absent, its estimator reports an actionable error; baseline and core scikit-learn models remain available.

When a learned model is selected for a tabular comparison, both `NaiveLastClose` and `NaiveLastReturn` are automatically included, even if they were not manually selected. This keeps simple references visible beside each model score.

### Prophet

Prophet is wrapped as a regressor (`_ProphetWrapper`) in `models.ml_models`. It receives the datetime-indexed feature frame and the selected-horizon return target, fits an additive trend/seasonality model on the date index, and predicts the horizon return at each feature row. Scaling is not applied because Prophet requires the original dates. Like the other models, it is evaluated on chronological data and is not a recursively generated price path.

## 06 · Read the scorecard carefully

| Metric | Interpretation | Direction to prefer |
|---|---|---|
| **MAE** | Mean absolute difference between predicted and actual target returns | Lower |
| **RMSE** | Square root of mean squared prediction error; larger errors receive more weight | Lower |
| **Directional accuracy** | Percentage of non-zero actual returns for which predicted and actual signs match | Higher |

### Risk metrics (Portfolio and backtest screens)

| Metric | Interpretation | Direction to prefer |
|---|---|---|
| **Sharpe ratio** | Mean excess return per unit of return volatility, annualized | Higher |
| **Maximum drawdown** | Largest peak-to-trough decline in cumulative equity | Lower (less negative) |
| **Value at Risk (VaR)** | Historical percentile loss at the configured confidence level | Lower (less negative) |

The app also plots predicted and actual returns and, where available, model training and validation curves. Metrics depend on the chosen ticker, observation window, split, features, estimator settings, and upstream data. A model ranking on one historical holdout does not establish that it will outperform on future observations.

> **A useful reading habit:** compare every complex model to a baseline, check the size and time span of the holdout, and look at the prediction chart instead of interpreting a single summary metric in isolation.

## 07 · From score to displayed forecast

The AI Forecast screen fits the selected baseline or classical ML model on the training partition. It divides the later chronological holdout into an earlier calibration partition and a separate evaluation partition, with a horizon-sized gap between them. The point metrics and interval coverage are reported on the evaluation partition; the prediction interval width is calibrated only on the calibration partition. The screen then estimates the selected horizon's cumulative return from the latest feature row. The displayed historical forecast anchor is the close on that same row; a separately fetched current quote is shown only as context. The illustrative implied price is:

```text
illustrative price = historical forecast anchor close × (1 + predicted horizon return)
```

The model's historical-origin return is not applied to today's quote. The implied value is a model output, not a price target, confidence interval, or guaranteed future quote.

### An important interface limitation

The sidebar exposes 1-, 3-, and 5-day horizon choices, but the AI Forecast implementation does not recursively generate a path or otherwise extend the model prediction across the selected number of days. Treat the shown horizon as a user selection, **not a validated multi-day forecast**.

Selecting LSTM or GRU in the shared model control does not train a neural network inside the AI Forecast screen; neural-network experiments are handled in the separate Neural Networks tab. Unsupported selections fall back to the core scikit-learn `HistGradientBoosting` model so the forecast remains available without optional integrations.

### Model persistence

The AI Forecast screen can persist fitted classical ML models to `artifacts/models/` using joblib (`models.persistence`). Each artifact records a fingerprint of the training features and targets, estimator parameters, selected horizon and date window, and Python / NumPy / scikit-learn / joblib versions. Reuse occurs only when this metadata matches the current run; stale, incompatible, corrupt, and legacy artifacts are ignored and retrained. This is a cache, not production model governance, and reproducing training still requires the source market-data snapshot.

### Session-state caching

`data.features` exposes `get_cached_supervised_dataset()` for session-state reuse keyed by ticker, horizon, and date window. AI Forecast currently builds its supervised dataset from the same freshly fetched, featured frame used for the latest model input and historical price anchor; this avoids mixing cached training rows with a separately refreshed forecast origin.

## 07b · Walk-forward strategy evaluation

The Research backtest (`models.strategy_validation`) refits the selected baseline or classical ML model for each expanding training window and evaluates predictions only in the following fold. A gap equal to the selected prediction horizon separates training and evaluation labels. Each fold starts flat; positions are not carried between folds, and the final signal in each fold cannot execute without a later fold observation.

A signal based on observation *t* is executed at the close of the next available observation (*t + 1*), the nearest executable point represented by the close-only input series. This prevents a strategy from acting at the same close used to calculate its features. The evaluator reports the strategy next to a cost-matched, long-only buy-and-hold benchmark. It tests the selected threshold alongside nearby thresholds and scales both transaction cost and slippage assumptions by 1×, 2×, and 3× while reusing each fold's predictions. These are sensitivity scenarios, not independently tuned strategies.

The screen reports mean fold returns, benchmark-relative excess, worst fold drawdown, and the observed return range across folds. The range is descriptive variation, **not** a statistical confidence interval; folds are chronological and not independent. There is no single continuous portfolio equity curve across folds because each fold is evaluated as a separate experiment. Stop-loss checks use closes, so intraday threshold crossings and fill prices are not modeled.

- **Position sizing:** a configurable fraction of capital is deployed per trade.
- **Transaction costs and slippage:** basis-point costs are applied on each trade side.
- **Stop-loss:** an optional per-trade stop-loss exits the position when the drawdown threshold is breached.
- **Mark-to-market equity:** equity is marked to market each observation, producing an equity curve and per-period returns.

Per-fold results include total return, trade count, win rate, Sharpe ratio, maximum drawdown, and value at risk. The Research summary emphasizes mean fold return, benchmark return, excess, worst fold drawdown, and return range. Short positions are idealized: there are no borrow fees, locate requirements, margin calls, or liquidity/volume constraints. This is a historical simulation of signals, not live paper trading or a profitability guarantee.

## 07c · Portfolio view

The Portfolio tab (`ui.portfolio`) is a multi-ticker screen. It fetches and cleans history for each selected ticker, aligns closes on common dates, and displays:

- A correlation matrix of ticker returns.
- Normalized equal-weight performance (each series starts at 1).
- An equal-weight portfolio summary: mean return, Sharpe ratio, maximum drawdown, and VaR.
- Per-ticker fundamentals from `yfinance` (market cap, P/E, dividend yield, beta, 52-week high/low).

It is an exploratory comparison view, not a portfolio optimizer or risk-management system.

## 07d · Fundamental data

`data.fetch` provides `fetch_fundamentals()` and `fetch_multi_fundamentals()`, which read company information through `yfinance.Ticker.info`. Returned fields include name, sector, industry, market cap, trailing and forward P/E, price-to-book, dividend yield, EPS, revenue, profit margin, beta, and 52-week high/low. Fundamentals are displayed in the Portfolio screen and are not features in the return-forecast models.

## 08 · News and sentiment are not part of this dashboard

The repository previously included helpers to retrieve ticker headlines and analyze headline text with VADER or FinBERT. Those modules are **not part of the current dashboard** and are not inputs to its displayed return forecasts.

## 09 · Reproduce an experiment

Run the app from an installed project environment:

```powershell
python -m streamlit run app.py
```

Recorded backtests save the cleaned, feature-engineered dataset as a compressed content-addressed CSV under `artifacts/experiments/data_snapshots/`. The JSONL run record keeps a SHA-256 fingerprint of the canonical CSV bytes, a separate checksum for the compressed snapshot, Yahoo Finance retrieval/source metadata, adjustment policy, raw quality summary, preprocessing policy, fold results, settings, random seed, project version, and installed package versions. Download a JSON report from the Research screen for a portable summary of run settings, benchmark results, fold outcomes, sensitivity results, and dataset fingerprint. Load a retained snapshot with `models.registry.load_data_snapshot(reference)` using the run's `run_metadata["data"]["snapshot"]` reference. This preserves the processed dataset, not the original provider response, and does not guarantee bit-for-bit model reproduction across different hardware or library builds.

The project pins a random seed in configuration for supported model components, but package versions are expressed as minimums and no dependency lockfile is provided. Core CI installs `requirements.txt`, compiles modules with the Python standard library, and runs tests on Python 3.10–3.13 without optional integrations.

## Boundaries worth keeping in view

- Market prices are uncertain and affected by events absent from historical features.
- Third-party quote and news data can be delayed, incomplete, revised, or unavailable.
- A chronological holdout and walk-forward scores provide historical evidence, not a performance guarantee.
- Directional accuracy can be close to chance, and aggregate metrics can hide periods of failure.
- The backtest engine applies costs, slippage, and an optional stop-loss to historical signals, but it is a historical simulation, not live paper trading or a profitability guarantee.
- The Portfolio view is equal-weight and exploratory, not a portfolio optimizer or risk-management system.
- Outputs are educational and experimental; they are not financial, investment, or trading advice.

<div align="center">

**The method is a map, not the territory.**

<sub>Observe carefully. Test in time order. Treat every forecast as uncertain.</sub>

</div>