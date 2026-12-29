"""Track 72 regression tests for YahooFinanceProvider and TwelveDataProvider hardening."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.data.twelve_data_provider import TwelveDataProvider
from src.data.yfinance_provider import YahooFinanceProvider


def test_yfinance_does_not_cache_transient_corporate_actions_error():
    provider = YahooFinanceProvider(history_ttl_seconds=300)
    calls = {"n": 0}

    class _TickerStub:
        @property
        def dividends(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient network timeout")
            return pd.Series([0.5], index=pd.to_datetime(["2025-01-15"]))

        @property
        def splits(self):
            return pd.Series(dtype=float)

    with patch("src.data.yfinance_provider.yf.Ticker", return_value=_TickerStub()):
        first = provider.fetch_corporate_actions("AAPL", "XNYS")
        assert first.empty
        # Must NOT have cached the error result
        second = provider.fetch_corporate_actions("AAPL", "XNYS")
        assert len(second) == 1
        assert calls["n"] == 2


def test_yfinance_rejects_nan_quote_and_invalid_ttls():
    for bad in (True, -1, 1.5):
        with pytest.raises(ValueError, match="quote_ttl_seconds"):
            YahooFinanceProvider(quote_ttl_seconds=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="history_ttl_seconds"):
            YahooFinanceProvider(history_ttl_seconds=bad)  # type: ignore[arg-type]

    provider = YahooFinanceProvider(quote_ttl_seconds=60)
    bad_ticker = SimpleNamespace(
        fast_info=SimpleNamespace(last_price=float("nan"), previous_close=100.0, currency="USD")
    )
    with patch("src.data.yfinance_provider.yf.Ticker", return_value=bad_ticker):
        res = provider.fetch_latest_quote("AAPL", "XNYS")
        assert res["status"] == "UNAVAILABLE"
        assert ("AAPL", "XNYS") not in provider._quote_cache


def test_twelve_data_rejects_invalid_params_and_falls_back_on_nan_payload():
    for bad_rpm in (True, 0, -5, 2.5):
        with pytest.raises(ValueError, match="max_requests_per_minute"):
            TwelveDataProvider(max_requests_per_minute=bad_rpm)  # type: ignore[arg-type]

    for bad_ttl in (True, -1, 1.5):
        with pytest.raises(ValueError, match="quote_ttl_seconds"):
            TwelveDataProvider(quote_ttl_seconds=bad_ttl)  # type: ignore[arg-type]

    fallback = MagicMock()
    fallback.fetch_latest_quote.return_value = {
        "ticker": "AAPL",
        "exchange": "XNYS",
        "last_price": 180.0,
        "status": "DELAYED",
        "provider": "YahooFinance",
    }
    provider = TwelveDataProvider(
        api_key="test-key-123",
        fallback_provider=fallback,
        quote_ttl_seconds=60,
    )

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"close": "NaN", "previous_close": "180.0"}

    with patch("src.data.twelve_data_provider.requests.get", return_value=mock_resp):
        quote = provider.fetch_latest_quote("AAPL", "XNYS")

    assert quote["provider"] == "YahooFinance"
    assert quote["last_price"] == 180.0
    assert ("AAPL", "XNYS") not in provider._quote_cache
