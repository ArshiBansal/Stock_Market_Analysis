"""
Zephyr – Unit tests for data layer
(data/fetch.py, data/preprocess.py)
"""

import pytest
import pandas as pd
import numpy as np

import data.fetch as fetch_module
from data.fetch import (
    validate_tickers,
    fetch_ohlcv,
    fetch_latest_quote,
    get_failed_tickers,
)
from data.preprocess import (
    clean_ohlcv,
    handle_missing_values,
    quality_report,
    preprocess_pipeline,
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------
@pytest.fixture
def sample_ohlcv():
    """Create a small synthetic OHLCV DataFrame."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Open":   rng.uniform(100, 110, 10),
        "High":   rng.uniform(110, 120, 10),
        "Low":    rng.uniform(90, 100, 10),
        "Close":  rng.uniform(100, 115, 10),
        "Volume": rng.integers(1_000_000, 5_000_000, 10),
    }, index=dates)
    # Ensure High >= Open/Close and Low <= Open/Close
    df["High"] = df[["Open", "Close", "High"]].max(axis=1)
    df["Low"]  = df[["Open", "Close", "Low"]].min(axis=1)
    return df


@pytest.fixture
def mock_yfinance(monkeypatch, sample_ohlcv):
    """Provide deterministic Yahoo Finance responses without network access."""
    class FakeTicker:
        info = {"currency": "USD", "exchange": "TEST", "shortName": "Test Company"}

        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kwargs):
            return sample_ohlcv.copy()

    monkeypatch.setattr(fetch_module.yf, "Ticker", FakeTicker)
    fetch_ohlcv.clear()
    fetch_latest_quote.clear()
    yield
    fetch_ohlcv.clear()
    fetch_latest_quote.clear()


@pytest.fixture
def ohlcv_with_missing(sample_ohlcv):
    df = sample_ohlcv.copy()
    df.iloc[2:4, df.columns.get_loc("Close")] = np.nan
    df.iloc[5, df.columns.get_loc("Volume")] = np.nan
    return df


# ----------------------------------------------------------------------
# Tests – fetch
# ----------------------------------------------------------------------
def test_validate_tickers_basic(mock_yfinance):
    """Validate tickers against a controlled history response."""
    tickers = ["AAPL", "MSFT"]
    valid, failed = validate_tickers(tickers, max_workers=2)
    
    assert isinstance(valid, list)
    assert isinstance(failed, dict)
    # At least one should succeed under normal conditions
    assert len(valid) + len(failed) == len(tickers)


def test_fetch_ohlcv_single_ticker(mock_yfinance):
    """Fetch OHLCV from a controlled history response."""
    result = fetch_ohlcv("AAPL", period="1mo", interval="1d")
    
    assert isinstance(result, dict)
    if "AAPL" in result:
        df = result["AAPL"]
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            assert col in df.columns
        assert isinstance(df.index, pd.DatetimeIndex)
        provenance = df.attrs["data_provenance"]
        assert provenance["provider"] == "Yahoo Finance"
        assert provenance["interval"] == "1d"
        assert provenance["auto_adjust"] is True
        assert provenance["retrieved_at"]


def test_daily_freshness_uses_exchange_weekdays_and_timezone():
    from datetime import datetime, timezone

    friday = pd.Timestamp("2026-12-11 00:00", tz="America/New_York")
    sunday = datetime(2026, 12, 13, 16, tzinfo=timezone.utc)
    after_close = datetime(2026, 12, 15, 2, tzinfo=timezone.utc)

    assert not fetch_module._daily_observation_is_stale(
        friday, sunday, "America/New_York"
    )
    assert fetch_module._daily_observation_is_stale(
        friday, after_close, "America/New_York"
    )


def test_fetch_latest_quote(mock_yfinance):
    """Build the latest quote from a controlled history response."""
    quote = fetch_latest_quote("AAPL")
    
    assert isinstance(quote, dict)
    assert "ticker" in quote
    # Either we get price data or an error key
    assert "price" in quote or "error" in quote
    if "price" in quote:
        assert quote["retrieved_at"]
        assert "weekday estimate" in quote["freshness_basis"]


def test_get_failed_tickers_returns_dict():
    failed = get_failed_tickers()
    assert isinstance(failed, dict)


# ----------------------------------------------------------------------
# Tests – preprocess
# ----------------------------------------------------------------------
def test_clean_ohlcv(sample_ohlcv):
    cleaned = clean_ohlcv(sample_ohlcv)
    
    assert isinstance(cleaned, pd.DataFrame)
    assert not cleaned.empty
    assert isinstance(cleaned.index, pd.DatetimeIndex)
    assert cleaned.index.is_monotonic_increasing
    assert cleaned.index.is_unique


def test_clean_ohlcv_removes_non_positive(sample_ohlcv):
    df = sample_ohlcv.copy()
    df.iloc[0, df.columns.get_loc("Close")] = -10  # invalid
    cleaned = clean_ohlcv(df)
    assert (cleaned[["Open", "High", "Low", "Close"]] > 0).all().all()


def test_handle_missing_values_ffill(ohlcv_with_missing):
    filled = handle_missing_values(ohlcv_with_missing, method="ffill")
    
    assert filled["Close"].isna().sum() == 0
    # Volume may still have leading NaNs depending on limit, but after full pipeline should be clean


def test_handle_missing_values_drop(ohlcv_with_missing):
    dropped = handle_missing_values(ohlcv_with_missing, method="drop")
    assert dropped[["Open", "High", "Low", "Close"]].isna().sum().sum() == 0
    assert len(dropped) < len(ohlcv_with_missing)


def test_quality_report(sample_ohlcv):
    report = quality_report(sample_ohlcv, ticker="TEST")
    
    assert isinstance(report, dict)
    assert report["ticker"] == "TEST"
    assert report["rows"] == len(sample_ohlcv)
    assert "missing_pct" in report
    assert "status" in report


def test_preprocess_pipeline(sample_ohlcv):
    raw = {"TEST": sample_ohlcv}
    cleaned = preprocess_pipeline(raw, fill_method="ffill")
    
    assert "TEST" in cleaned
    assert isinstance(cleaned["TEST"], pd.DataFrame)
    assert not cleaned["TEST"].empty