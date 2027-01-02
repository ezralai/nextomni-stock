"""Yahoo Finance data provider implementation for NextOmni Stock.

Retrieves historical OHLCV, dividends, and stock splits for NYSE and Bursa Malaysia.
"""

import math
from numbers import Integral
import threading
import time
from typing import Any, Dict, Tuple
import pandas as pd
import yfinance as yf

from src.config import FEED_DELAYED, FEED_EOD
from src.data.base_provider import BaseMarketDataProvider
from src.security.validators import validate_exchange, validate_session_date, validate_ticker


class YahooFinanceProvider(BaseMarketDataProvider):
    """Market data provider using yfinance with monotonic client-side TTL caching."""

    def __init__(
        self,
        quote_ttl_seconds: int = 30,
        history_ttl_seconds: int = 300,
    ):
        if (
            isinstance(quote_ttl_seconds, bool)
            or not isinstance(quote_ttl_seconds, Integral)
            or int(quote_ttl_seconds) < 0
        ):
            raise ValueError(f"quote_ttl_seconds must be >= 0, got {quote_ttl_seconds}")
        if (
            isinstance(history_ttl_seconds, bool)
            or not isinstance(history_ttl_seconds, Integral)
            or int(history_ttl_seconds) < 0
        ):
            raise ValueError(f"history_ttl_seconds must be >= 0, got {history_ttl_seconds}")
        self.quote_ttl_seconds = int(quote_ttl_seconds)
        self.history_ttl_seconds = int(history_ttl_seconds)
        self._lock = threading.Lock()
        self._quote_cache: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
        self._history_cache: Dict[Tuple[str, str, str, str], Tuple[float, pd.DataFrame, Dict[str, Any]]] = {}
        self._actions_cache: Dict[Tuple[str, str], Tuple[float, pd.DataFrame]] = {}

    def clear_cache(self) -> None:
        """Clear in-memory TTL caches."""
        with self._lock:
            self._quote_cache.clear()
            self._history_cache.clear()
            self._actions_cache.clear()

    @property
    def name(self) -> str:
        return "YahooFinance"

    def _resolve_symbol(self, ticker: str, exchange: str) -> str:
        """Resolve ticker symbol according to exchange convention."""
        clean_ticker = ticker.strip().upper()
        if exchange == "XKLS" and not clean_ticker.endswith(".KL"):
            return f"{clean_ticker}.KL"
        return clean_ticker

    def fetch_historical_data(
        self,
        ticker: str,
        exchange: str,
        start_date: str,
        end_date: str,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Fetch historical daily OHLCV observations with client-side TTL caching."""
        clean_ticker = validate_ticker(ticker)
        clean_exchange = validate_exchange(exchange)
        clean_start = validate_session_date(start_date)
        clean_end = validate_session_date(end_date)
        if clean_start > clean_end:
            raise ValueError(f"start_date ({clean_start}) cannot be after end_date ({clean_end}).")

        cache_key = (clean_ticker, clean_exchange, clean_start, clean_end)
        now = time.monotonic()
        if self.history_ttl_seconds > 0:
            with self._lock:
                cached = self._history_cache.get(cache_key)
                if cached is not None and (now - cached[0]) < self.history_ttl_seconds:
                    return cached[1].copy(), dict(cached[2])

        symbol = self._resolve_symbol(clean_ticker, clean_exchange)
        yf_ticker = yf.Ticker(symbol)

        # Download historical data including corporate actions
        hist = yf_ticker.history(start=clean_start, end=clean_end, auto_adjust=False)

        if hist.empty:
            return pd.DataFrame(), {"error": "Empty dataset returned from Yahoo Finance", "symbol": symbol}

        # Store raw payload for audit
        sample_records = hist.head(3).reset_index().astype(str).to_dict(orient="records")
        raw_payload = {
            "symbol": symbol,
            "exchange": clean_exchange,
            "start_date": clean_start,
            "end_date": clean_end,
            "records_count": len(hist),
            "columns": list(hist.columns),
            "sample_head": sample_records,
        }

        # Normalize dataframe
        df = hist.reset_index()

        # Handle timezone in Date index
        date_col = "Date" if "Date" in df.columns else "Datetime"
        if pd.api.types.is_datetime64_any_dtype(df[date_col]):
            # Strip timezone to get pure local exchange session date
            df["session_date"] = df[date_col].dt.strftime("%Y-%m-%d")
        else:
            df["session_date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")

        # Column normalization
        col_map = {
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
        df = df.rename(columns=col_map)

        # If Adj Close is missing (rare in auto_adjust=False), fall back to close
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"]

        # Ensure all required numeric columns are present and clean
        req_cols = ["session_date", "open", "high", "low", "close", "adj_close", "volume"]
        if not set(req_cols).issubset(df.columns):
            return pd.DataFrame(), {"error": "Missing required OHLCV columns from Yahoo Finance", "symbol": symbol}
        df = df[req_cols].copy()
        num_cols = ["open", "high", "low", "close", "adj_close", "volume"]
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
        df = df.dropna(subset=req_cols).copy()
        if df.empty:
            return pd.DataFrame(), raw_payload

        df["open"] = df["open"].astype(float)
        df["high"] = df["high"].astype(float)
        df["low"] = df["low"].astype(float)
        df["close"] = df["close"].astype(float)
        df["adj_close"] = df["adj_close"].astype(float)
        df["volume"] = df["volume"].clip(lower=0.0).astype(int)

        df["data_status"] = FEED_EOD
        df["provider"] = self.name
        df["ticker"] = clean_ticker
        df["exchange"] = clean_exchange

        # Sort chronologically ascending
        df = df.sort_values("session_date", ascending=True).reset_index(drop=True)

        if self.history_ttl_seconds > 0 and not df.empty:
            with self._lock:
                self._history_cache[cache_key] = (time.monotonic(), df.copy(), dict(raw_payload))

        return df, raw_payload

    def fetch_corporate_actions(
        self,
        ticker: str,
        exchange: str,
    ) -> pd.DataFrame:
        """Fetch historical dividends and stock splits with validation and TTL caching."""
        clean_ticker = validate_ticker(ticker)
        clean_exchange = validate_exchange(exchange)
        cache_key = (clean_ticker, clean_exchange)

        now = time.monotonic()
        if self.history_ttl_seconds > 0:
            with self._lock:
                cached = self._actions_cache.get(cache_key)
                if cached is not None and (now - cached[0]) < self.history_ttl_seconds:
                    return cached[1].copy()

        symbol = self._resolve_symbol(clean_ticker, clean_exchange)
        yf_ticker = yf.Ticker(symbol)

        records = []
        had_error = False
        try:
            # Dividends
            dividends = yf_ticker.dividends
            if dividends is not None and not dividends.empty:
                for dt, val in dividends.items():
                    f_val = float(val)
                    if not math.isfinite(f_val):
                        continue
                    date_str = pd.to_datetime(dt).strftime("%Y-%m-%d")
                    records.append(
                        {"action_date": date_str, "action_type": "DIVIDEND", "value": f_val}
                    )

            # Splits
            splits = yf_ticker.splits
            if splits is not None and not splits.empty:
                for dt, val in splits.items():
                    f_val = float(val)
                    if not math.isfinite(f_val):
                        continue
                    date_str = pd.to_datetime(dt).strftime("%Y-%m-%d")
                    records.append(
                        {"action_date": date_str, "action_type": "SPLIT", "value": f_val}
                    )
        except Exception:
            had_error = True

        if not records:
            res_df = pd.DataFrame(columns=["action_date", "action_type", "value"])
        else:
            res_df = pd.DataFrame(records).sort_values("action_date").reset_index(drop=True)

        if self.history_ttl_seconds > 0 and not had_error:
            with self._lock:
                self._actions_cache[cache_key] = (time.monotonic(), res_df.copy())

        return res_df

    def fetch_latest_quote(
        self,
        ticker: str,
        exchange: str,
    ) -> Dict[str, Any]:
        """Fetch the latest available quote metadata with client-side TTL caching."""
        clean_ticker = validate_ticker(ticker)
        clean_exchange = validate_exchange(exchange)
        cache_key = (clean_ticker, clean_exchange)

        now = time.monotonic()
        if self.quote_ttl_seconds > 0:
            with self._lock:
                cached = self._quote_cache.get(cache_key)
                if cached is not None and (now - cached[0]) < self.quote_ttl_seconds:
                    return dict(cached[1])

        symbol = self._resolve_symbol(clean_ticker, clean_exchange)
        try:
            yf_ticker = yf.Ticker(symbol)
            info = yf_ticker.fast_info
            last_price = float(info.last_price)
            if not math.isfinite(last_price) or last_price <= 0:
                raise ValueError(f"Non-finite or non-positive last_price: {last_price}")
            raw_prev = getattr(info, "previous_close", last_price)
            prev_close = float(raw_prev) if raw_prev is not None else last_price
            if not math.isfinite(prev_close) or prev_close <= 0:
                prev_close = last_price
            change = last_price - prev_close
            pct_change = (change / prev_close) * 100 if prev_close > 0 else 0.0

            quote = {
                "ticker": clean_ticker,
                "exchange": clean_exchange,
                "symbol": symbol,
                "last_price": last_price,
                "previous_close": prev_close,
                "change": change,
                "pct_change": pct_change,
                "currency": getattr(info, "currency", None) or "USD",
                "status": FEED_DELAYED,
                "provider": self.name,
            }
            if self.quote_ttl_seconds > 0:
                with self._lock:
                    self._quote_cache[cache_key] = (time.monotonic(), dict(quote))
            return quote
        except Exception as e:
            return {
                "ticker": clean_ticker,
                "exchange": clean_exchange,
                "symbol": symbol,
                "error": str(e),
                "status": "UNAVAILABLE",
                "provider": self.name,
            }
