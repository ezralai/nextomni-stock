"""Twelve Data market data provider implementation for NextOmni Stock.

Provides real-time quotes, rate-limiting guards (8 req/min for free tier),
and seamless fallback to Yahoo Finance when API keys are absent or quotas are reached.
"""

import math
from numbers import Integral
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple
import requests
import pandas as pd

from src.config import FEED_REALTIME, SUPPORTED_EXCHANGES
from src.data.base_provider import BaseMarketDataProvider
from src.data.rate_limiter import ProviderQuotaTracker, get_quota_tracker
from src.data.yfinance_provider import YahooFinanceProvider
from src.security.validators import validate_exchange, validate_ticker


class TwelveDataProvider(BaseMarketDataProvider):
    """Market data provider using Twelve Data API with Yahoo Finance fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_requests_per_minute: int = 8,
        fallback_provider: Optional[BaseMarketDataProvider] = None,
        quota_tracker: Optional[ProviderQuotaTracker] = None,
        quote_ttl_seconds: int = 0,
    ):
        if (
            isinstance(max_requests_per_minute, bool)
            or not isinstance(max_requests_per_minute, Integral)
            or int(max_requests_per_minute) < 1
        ):
            raise ValueError(
                f"max_requests_per_minute must be >= 1, got {max_requests_per_minute}"
            )
        if (
            isinstance(quote_ttl_seconds, bool)
            or not isinstance(quote_ttl_seconds, Integral)
            or int(quote_ttl_seconds) < 0
        ):
            raise ValueError(f"quote_ttl_seconds must be >= 0, got {quote_ttl_seconds}")
        self.api_key = api_key if api_key is not None else os.getenv("NEXTOMNI_STOCK_TWELVE_DATA_API_KEY", "")
        self.max_requests_per_minute = int(max_requests_per_minute)
        self.quote_ttl_seconds = int(quote_ttl_seconds)
        self._lock = threading.Lock()
        self._quote_cache: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
        self.fallback = fallback_provider or YahooFinanceProvider()
        if quota_tracker is not None:
            self.quota_tracker = quota_tracker
        elif max_requests_per_minute == 8:
            self.quota_tracker = get_quota_tracker("TwelveData", max_requests_per_minute=8)
        else:
            self.quota_tracker = ProviderQuotaTracker(
                provider="TwelveData", max_requests_per_minute=max_requests_per_minute
            )

    def clear_cache(self) -> None:
        """Clear in-memory quote TTL cache."""
        with self._lock:
            self._quote_cache.clear()

    @property
    def name(self) -> str:
        return "TwelveData"

    def _resolve_symbol(self, ticker: str, exchange: str) -> str:
        """Map internal ticker to Twelve Data format."""
        clean = ticker.strip().upper()
        if exchange == "XKLS":
            # Twelve Data format for Bursa Malaysia is TICKER:KLSE or TICKER:MYX
            base = clean.replace(".KL", "")
            return f"{base}:KLSE"
        return clean

    def _check_rate_limit(self) -> bool:
        """Sliding window rate limit check via thread-safe quota tracker."""
        return self.quota_tracker.acquire()

    def _record_request(self) -> None:
        """No-op retained for backwards compatibility (handled by quota_tracker.acquire)."""
        pass

    def fetch_latest_quote(
        self,
        ticker: str,
        exchange: str,
    ) -> Dict[str, Any]:
        """Fetch the latest quote using Twelve Data or fallback to Yahoo Finance."""
        clean_ticker = validate_ticker(ticker)
        clean_exchange = validate_exchange(exchange)
        cache_key = (clean_ticker, clean_exchange)

        if self.quote_ttl_seconds > 0:
            now = time.monotonic()
            with self._lock:
                cached = self._quote_cache.get(cache_key)
                if cached is not None and (now - cached[0]) < self.quote_ttl_seconds:
                    return dict(cached[1])

        if not self.api_key:
            # Fallback directly when no API key configured
            fb_quote = dict(self.fallback.fetch_latest_quote(clean_ticker, clean_exchange))
            fb_quote["note"] = "Twelve Data API key not configured; using Yahoo Finance fallback."
            return fb_quote

        if not self._check_rate_limit():
            # Rate limit reached; fall back transparently
            self.quota_tracker.record_failover()
            fb_quote = dict(self.fallback.fetch_latest_quote(clean_ticker, clean_exchange))
            fb_quote["note"] = (
                f"Twelve Data rate limit ({self.max_requests_per_minute} req/min) active; "
                "using Yahoo Finance fallback."
            )
            return fb_quote

        symbol = self._resolve_symbol(clean_ticker, clean_exchange)
        url = "https://api.twelvedata.com/quote"
        params = {"symbol": symbol}
        headers = {"Authorization": f"apikey {self.api_key}"}

        try:
            self._record_request()
            resp = requests.get(url, params=params, headers=headers, timeout=5)
            if resp.status_code != 200:
                self.quota_tracker.record_failover()
                fb_quote = dict(self.fallback.fetch_latest_quote(clean_ticker, clean_exchange))
                fb_quote["note"] = f"Twelve Data HTTP {resp.status_code}; fallback applied."
                return fb_quote

            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Twelve Data returned non-object JSON payload.")
            # Handle Twelve Data error responses (including HTTP 200 quota errors)
            if "code" in data and data.get("status") == "error":
                self.quota_tracker.record_failover()
                fb_quote = dict(self.fallback.fetch_latest_quote(clean_ticker, clean_exchange))
                err_msg = str(data.get("message", "API error")).replace(self.api_key, "***")
                fb_quote["note"] = f"Twelve Data message: {err_msg}; fallback applied."
                return fb_quote

            # Successful real-time quote parsing (reject non-finite/non-positive close)
            raw_close = data.get("close") if data.get("close") is not None else data.get("previous_close")
            close_price = float(raw_close) if raw_close is not None else float("nan")
            if not math.isfinite(close_price) or close_price <= 0:
                raise ValueError(f"Non-finite or non-positive Twelve Data close price: {raw_close}")

            raw_prev = data.get("previous_close")
            prev_close = float(raw_prev) if raw_prev is not None else close_price
            if not math.isfinite(prev_close) or prev_close <= 0:
                prev_close = close_price

            raw_change = data.get("change")
            change = float(raw_change) if raw_change is not None else (close_price - prev_close)
            if not math.isfinite(change):
                change = close_price - prev_close

            raw_pct = data.get("percent_change")
            pct_change = (
                float(raw_pct)
                if raw_pct is not None
                else ((change / prev_close * 100) if prev_close > 0 else 0.0)
            )
            if not math.isfinite(pct_change):
                pct_change = (change / prev_close * 100) if prev_close > 0 else 0.0

            default_currency = (
                SUPPORTED_EXCHANGES[clean_exchange].currency
                if clean_exchange in SUPPORTED_EXCHANGES
                else "USD"
            )
            def _opt_finite_float(val: Any) -> Optional[float]:
                if val is None or val == "" or isinstance(val, bool):
                    return None
                try:
                    f = float(val)
                    return f if math.isfinite(f) else None
                except (TypeError, ValueError):
                    return None

            opt_vol = _opt_finite_float(data.get("volume"))
            result = {
                "ticker": clean_ticker,
                "exchange": clean_exchange,
                "symbol": symbol,
                "last_price": close_price,
                "previous_close": prev_close,
                "change": change,
                "pct_change": pct_change,
                "open": _opt_finite_float(data.get("open")),
                "high": _opt_finite_float(data.get("high")),
                "low": _opt_finite_float(data.get("low")),
                "volume": int(opt_vol) if opt_vol is not None and opt_vol >= 0 else None,
                "currency": str(data.get("currency") or default_currency),
                "status": FEED_REALTIME,
                "provider": self.name,
                "timestamp": data.get("timestamp"),
            }
            if self.quote_ttl_seconds > 0:
                with self._lock:
                    self._quote_cache[cache_key] = (time.monotonic(), dict(result))
            return result
        except Exception as e:
            self.quota_tracker.record_failover()
            fb_quote = dict(self.fallback.fetch_latest_quote(clean_ticker, clean_exchange))
            safe_err = str(e).replace(self.api_key, "***") if self.api_key else str(e)
            fb_quote["note"] = f"Twelve Data exception ({safe_err}); fallback applied."
            return fb_quote

    def fetch_historical_data(
        self,
        ticker: str,
        exchange: str,
        start_date: str,
        end_date: str,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Fetch historical daily OHLCV series (delegates to Yahoo Finance)."""
        return self.fallback.fetch_historical_data(
            validate_ticker(ticker), validate_exchange(exchange), start_date, end_date
        )

    def fetch_corporate_actions(
        self,
        ticker: str,
        exchange: str,
    ) -> pd.DataFrame:
        """Fetch corporate actions (dividends and splits via Yahoo Finance)."""
        return self.fallback.fetch_corporate_actions(
            validate_ticker(ticker), validate_exchange(exchange)
        )
