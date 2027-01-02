"""Real-time market monitoring service for NextOmni Stock (nextomni-stock).

Orchestrates multi-provider quote polling, client-side TTL caching,
exchange session state tracking, and clear data latency labeling.
"""

from dataclasses import dataclass, replace
import math
from numbers import Integral
import threading
import time
from typing import Dict, List, Optional, Tuple

from src.config import INITIAL_TICKERS, SUPPORTED_EXCHANGES
from src.data.base_provider import BaseMarketDataProvider
from src.data.session_status import ExchangeSessionEngine, SessionStatusInfo
from src.data.twelve_data_provider import TwelveDataProvider
from src.security.validators import validate_exchange, validate_ticker


@dataclass(frozen=True)
class MarketQuote:
    """Enriched market quote with operational session state and latency badge."""
    ticker: str
    exchange: str
    exchange_name: str
    last_price: float
    previous_close: float
    change: float
    pct_change: float
    currency: str
    latency_badge: str
    session_status: str
    is_market_open: bool
    local_time: str
    next_event: str
    provider: str
    cached: bool
    note: str


class MarketMonitorService:
    """Service providing cached, enriched market quotes across supported exchanges."""

    def __init__(
        self,
        provider: Optional[BaseMarketDataProvider] = None,
        cache_ttl_seconds: int = 60,
    ):
        if (
            isinstance(cache_ttl_seconds, bool)
            or not isinstance(cache_ttl_seconds, Integral)
            or int(cache_ttl_seconds) < 0
        ):
            raise ValueError(f"cache_ttl_seconds must be >= 0, got {cache_ttl_seconds}")
        self.provider = provider or TwelveDataProvider()
        self.cache_ttl = int(cache_ttl_seconds)
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str], Tuple[float, MarketQuote]] = {}

    def clear_cache(self) -> None:
        """Clear all cached market quotes."""
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _infer_exchange(ticker: str) -> str:
        """Infer default exchange MIC from ticker suffix or INITIAL_TICKERS registry."""
        clean_t = validate_ticker(ticker)
        for exc, ticker_list in INITIAL_TICKERS.items():
            if clean_t in ticker_list:
                return exc
        return "XKLS" if clean_t.endswith(".KL") else "XNYS"

    @staticmethod
    def _safe_float(val: object, default: float = 0.0) -> float:
        if isinstance(val, bool):
            return default
        try:
            f = float(val)  # type: ignore[arg-type]
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    def get_quote(
        self,
        ticker: str,
        exchange: str,
        force_refresh: bool = False,
    ) -> MarketQuote:
        """Fetch quote enriched with exchange operational status and latency labeling."""
        clean_ticker = validate_ticker(ticker)
        clean_exchange = validate_exchange(exchange)
        cache_key = (clean_ticker, clean_exchange)

        now = time.monotonic()
        if not force_refresh:
            with self._lock:
                entry = self._cache.get(cache_key)
                if entry is not None:
                    timestamp, cached_quote = entry
                    if now - timestamp < self.cache_ttl:
                        return replace(cached_quote, cached=True)

        # 1. Fetch quote payload from provider
        quote_data = self.provider.fetch_latest_quote(clean_ticker, clean_exchange)
        if not isinstance(quote_data, dict):
            quote_data = {
                "status": "ERROR",
                "provider": self.provider.name,
                "note": "Provider returned non-dict quote payload.",
            }

        # 2. Compute live session status from exchange calendar engine
        sess_info: SessionStatusInfo = ExchangeSessionEngine.get_status(clean_exchange)

        next_event = ""
        if sess_info.is_open and sess_info.next_close:
            next_event = f"Closes at {sess_info.next_close}"
        elif not sess_info.is_open and sess_info.next_open:
            next_event = f"Opens at {sess_info.next_open}"
        else:
            next_event = sess_info.details

        # Extract values with safe finite defaults
        last_price = self._safe_float(quote_data.get("last_price"), 0.0)
        prev_close = self._safe_float(quote_data.get("previous_close"), last_price)
        change = self._safe_float(quote_data.get("change"), last_price - prev_close)
        pct_change = self._safe_float(quote_data.get("pct_change"), 0.0)
        default_currency = (
            SUPPORTED_EXCHANGES[clean_exchange].currency
            if clean_exchange in SUPPORTED_EXCHANGES
            else "USD"
        )
        currency = str(quote_data.get("currency") or default_currency)
        latency_badge = str(quote_data.get("status") or "UNKNOWN")
        provider_name = str(quote_data.get("provider") or self.provider.name)
        note = str(quote_data.get("note") or "")

        quote = MarketQuote(
            ticker=clean_ticker,
            exchange=clean_exchange,
            exchange_name=SUPPORTED_EXCHANGES[clean_exchange].name if clean_exchange in SUPPORTED_EXCHANGES else clean_exchange,
            last_price=last_price,
            previous_close=prev_close,
            change=change,
            pct_change=pct_change,
            currency=currency,
            latency_badge=latency_badge,
            session_status=sess_info.status,
            is_market_open=sess_info.is_open,
            local_time=sess_info.local_time,
            next_event=next_event,
            provider=provider_name,
            cached=False,
            note=note,
        )

        # Do not poison the TTL cache with ERROR quotes
        if self.cache_ttl > 0 and latency_badge.upper() != "ERROR":
            with self._lock:
                self._cache[cache_key] = (time.monotonic(), quote)
        return quote

    def get_multi_quotes(
        self,
        tickers: Optional[List[str]] = None,
        exchange: Optional[str] = None,
        force_refresh: bool = False,
    ) -> List[MarketQuote]:
        """Fetch quotes for multiple tickers or all configured default tickers."""
        if isinstance(tickers, str):
            raise ValueError("tickers must be a list of ticker symbols, not a bare string.")
        quotes = []
        clean_exchange = validate_exchange(exchange) if exchange else None

        if tickers and clean_exchange:
            for t in tickers:
                quotes.append(self.get_quote(t, clean_exchange, force_refresh=force_refresh))
        elif tickers:
            for t in tickers:
                inferred_exc = self._infer_exchange(t)
                quotes.append(self.get_quote(t, inferred_exc, force_refresh=force_refresh))
        elif clean_exchange:
            target_tickers = INITIAL_TICKERS.get(clean_exchange, [])
            for t in target_tickers:
                quotes.append(self.get_quote(t, clean_exchange, force_refresh=force_refresh))
        else:
            # Query all supported exchanges
            for exc, ticker_list in INITIAL_TICKERS.items():
                for t in ticker_list:
                    quotes.append(self.get_quote(t, exc, force_refresh=force_refresh))
        return quotes
