"""
Zephyr – Data fetching module
Responsible for downloading OHLCV data via yfinance,
validating tickers, handling failures and providing latest quotes.
"""

from __future__ import annotations

import logging
import streamlit as st
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    ALL_TICKERS,
    DEFAULT_HISTORY_PERIOD,
    TICKER_TO_REGION,
    CACHE_TTL_SECONDS,
    DEFAULT_REFRESH,
)

logger = logging.getLogger(__name__)

FETCH_CACHE_TTL = CACHE_TTL_SECONDS[DEFAULT_REFRESH]

# Global registry of tickers that failed during the current session
_FAILED_TICKERS: Dict[str, str] = {}


def get_failed_tickers() -> Dict[str, str]:
    """Return a copy of the failed-ticker registry."""
    return _FAILED_TICKERS.copy()


def _clear_failed_tickers() -> None:
    _FAILED_TICKERS.clear()


def _market_timezone(name: Optional[str]) -> ZoneInfo:
    if name:
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError:
            logger.warning("Unknown exchange timezone %r; using UTC for freshness checks", name)
    return ZoneInfo("UTC")


def _expected_latest_weekday(now_local: datetime):
    """Approximate the latest complete weekday observation, without holiday data."""
    if now_local.weekday() < 5 and now_local.hour >= 20:
        return now_local.date()
    expected = now_local.date() - timedelta(days=1)
    while expected.weekday() >= 5:
        expected -= timedelta(days=1)
    return expected


def _daily_observation_is_stale(
    observation_timestamp,
    now: datetime,
    exchange_timezone: Optional[str] = None,
) -> bool:
    """Weekday-based daily-bar freshness estimate; exchange holidays are not modeled."""
    market_tz = _market_timezone(exchange_timezone)
    observed = pd.Timestamp(observation_timestamp)
    if observed.tzinfo is None:
        observed = observed.tz_localize(market_tz)
    else:
        observed = observed.tz_convert(market_tz)
    now_local = now.astimezone(market_tz)
    return observed.date() < _expected_latest_weekday(now_local)


def validate_tickers(
    tickers: Optional[List[str]] = None,
    max_workers: int = 8,
) -> Tuple[List[str], Dict[str, str]]:
    """
    Validate that tickers return usable data from Yahoo Finance.

    Returns
    -------
    valid : list of tickers that returned at least some data
    failed : dict {ticker: reason}
    """
    if tickers is None:
        tickers = ALL_TICKERS

    _clear_failed_tickers()
    valid: List[str] = []
    failed: Dict[str, str] = {}

    def _check(ticker: str) -> Tuple[str, bool, str]:
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period="5d", auto_adjust=True)
            if hist.empty:
                return ticker, False, "Empty history"
            return ticker, True, ""
        except Exception as e:
            return ticker, False, str(e)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_check, t): t for t in tickers}
        for future in as_completed(futures):
            ticker, ok, reason = future.result()
            if ok:
                valid.append(ticker)
            else:
                failed[ticker] = reason
                _FAILED_TICKERS[ticker] = reason
                logger.warning(f"Ticker validation failed for {ticker}: {reason}")

    logger.info(f"Validated {len(valid)}/{len(tickers)} tickers successfully.")
    return valid, failed


@st.cache_data(ttl=FETCH_CACHE_TTL, hash_funcs={list: tuple}, show_spinner=False)
def fetch_ohlcv(
    tickers: List[str] | str,
    period: str = DEFAULT_HISTORY_PERIOD,
    interval: str = "1d",
    start: Optional[str] = None,
    end: Optional[str] = None,
    auto_adjust: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Download OHLCV data for one or more tickers.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    results: Dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            t = yf.Ticker(ticker)
            if start or end:
                df = t.history(
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=auto_adjust,
                    actions=False,
                )
            else:
                df = t.history(
                    period=period,
                    interval=interval,
                    auto_adjust=auto_adjust,
                    actions=False,
                )

            if df.empty:
                msg = "Empty DataFrame returned"
                _FAILED_TICKERS[ticker] = msg
                logger.warning(f"{ticker}: {msg}")
                continue

            # Standardise column names
            df = df.rename(columns=str.title)
            required = {"Open", "High", "Low", "Close", "Volume"}
            if not required.issubset(df.columns):
                msg = f"Missing columns: {required - set(df.columns)}"
                _FAILED_TICKERS[ticker] = msg
                logger.warning(f"{ticker}: {msg}")
                continue

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index)

            # Make index timezone-naive
            if df.index.tz is not None:
                df.index = df.index.tz_convert("UTC").tz_localize(None)

            df["Ticker"] = ticker
            df["Region"] = TICKER_TO_REGION.get(ticker, "Unknown")
            df.attrs["data_provenance"] = {
                "provider": "Yahoo Finance",
                "adapter": "yfinance",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "interval": interval,
                "auto_adjust": auto_adjust,
                "requested_period": period if not (start or end) else None,
                "requested_start": start,
                "requested_end": end,
            }

            results[ticker] = df
            _FAILED_TICKERS.pop(ticker, None)

        except Exception as e:
            msg = str(e)
            _FAILED_TICKERS[ticker] = msg
            logger.error(f"Failed to fetch {ticker}: {msg}")

    return results


@st.cache_data(ttl=FETCH_CACHE_TTL, show_spinner=False)
def fetch_latest_quote(ticker: str) -> Dict:
    """
    Fetch the most recent available quote information for a single ticker.
    """
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        hist = t.history(period="5d", interval="1d", auto_adjust=True)
        retrieved_at = datetime.now(timezone.utc)

        if hist.empty:
            return {
                "ticker": ticker,
                "error": "No data returned",
                "stale": True,
                "retrieved_at": retrieved_at.isoformat(),
            }

        last = hist.iloc[-1]
        prev = hist.iloc[-2] if len(hist) > 1 else last

        price = float(last["Close"])
        prev_close = float(prev["Close"])
        change = price - prev_close
        change_pct = (change / prev_close * 100) if prev_close else 0.0

        # ---------- Timestamp handling ----------
        market_tz_name = info.get("exchangeTimezoneName")
        market_tz = _market_timezone(market_tz_name)
        last_ts = pd.Timestamp(hist.index[-1])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize(market_tz)
        else:
            last_ts = last_ts.tz_convert(market_tz)
        age_hours = (
            retrieved_at - last_ts.to_pydatetime().astimezone(timezone.utc)
        ).total_seconds() / 3600
        stale = _daily_observation_is_stale(last_ts, retrieved_at, market_tz_name)

        return {
            "ticker": ticker,
            "price": round(price, 4),
            "change": round(change, 4),
            "change_pct": round(change_pct, 2),
            "volume": int(last["Volume"]),
            "high": round(float(last["High"]), 4),
            "low": round(float(last["Low"]), 4),
            "open": round(float(last["Open"]), 4),
            "prev_close": round(prev_close, 4),
            "timestamp": last_ts.to_pydatetime(),
            "age_hours": round(age_hours, 1),
            "stale": stale,
            "retrieved_at": retrieved_at.isoformat(),
            "freshness_basis": (
                "weekday estimate with a 20:00 exchange-local cutoff; "
                "exchange holidays are not modeled"
            ),
            "currency": info.get("currency", "N/A"),
            "exchange": info.get("exchange", "N/A"),
            "region": TICKER_TO_REGION.get(ticker, "Unknown"),
            "name": info.get("shortName") or info.get("longName") or ticker,
        }

    except Exception as e:
        logger.error(f"Latest quote failed for {ticker}: {e}")
        return {
            "ticker": ticker,
            "error": str(e),
            "stale": True,
        }


def fetch_fundamentals(ticker: str) -> Dict:
    """Fetch fundamental/company info for a single ticker via yfinance."""
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        return {
            "ticker": ticker,
            "name": info.get("shortName") or info.get("longName") or ticker,
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "price_to_book": info.get("priceToBook"),
            "dividend_yield": info.get("dividendYield"),
            "eps": info.get("trailingEps"),
            "revenue": info.get("totalRevenue"),
            "profit_margin": info.get("profitMargins"),
            "beta": info.get("beta"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "currency": info.get("currency", "N/A"),
            "exchange": info.get("exchange", "N/A"),
        }
    except Exception as e:
        logger.error(f"Fundamentals failed for {ticker}: {e}")
        return {"ticker": ticker, "error": str(e)}
