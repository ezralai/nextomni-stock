"""Track 37 regression tests for MarketMonitorService ticker-only queries, thread-safe cache, and bounds."""

from unittest.mock import MagicMock
import pytest

from src.data.monitor import MarketMonitorService


def test_get_multi_quotes_honors_tickers_without_exchange_and_normalizes_lowercase_exchange():
    mock_provider = MagicMock()
    mock_provider.name = "MockProvider"
    mock_provider.fetch_latest_quote.return_value = {
        "last_price": 150.0,
        "previous_close": 148.0,
        "change": 2.0,
        "pct_change": 1.35,
        "status": "REALTIME",
    }

    svc = MarketMonitorService(provider=mock_provider, cache_ttl_seconds=60)

    # Previously ignored `tickers=["JPM"]` when `exchange=None` and fetched all 6 default tickers!
    quotes = svc.get_multi_quotes(tickers=["JPM", "1155.KL"], exchange=None)
    assert len(quotes) == 2
    assert (quotes[0].ticker, quotes[0].exchange) == ("JPM", "XNYS")
    assert (quotes[1].ticker, quotes[1].exchange) == ("1155.KL", "XKLS")

    # Lowercase exchange should normalize cleanly to XNYS
    nyse_quotes = svc.get_multi_quotes(exchange="xnys")
    assert len(nyse_quotes) >= 1
    assert all(q.exchange == "XNYS" for q in nyse_quotes)


def test_monitor_cache_clear_negative_ttl_and_non_finite_payload_guards():
    with pytest.raises(ValueError, match="cache_ttl_seconds"):
        MarketMonitorService(provider=MagicMock(), cache_ttl_seconds=-1)

    mock_provider = MagicMock()
    mock_provider.name = "MockProvider"
    mock_provider.fetch_latest_quote.return_value = {
        "last_price": float("nan"),
        "previous_close": None,
        "change": float("inf"),
        "pct_change": "bad",
        "status": "DELAYED",
    }

    svc = MarketMonitorService(provider=mock_provider, cache_ttl_seconds=60)
    q1 = svc.get_quote("JPM", "XNYS")
    assert q1.cached is False
    assert q1.last_price == 0.0
    assert q1.change == 0.0
    assert q1.pct_change == 0.0

    q2 = svc.get_quote("JPM", "XNYS")
    assert q2.cached is True
    assert mock_provider.fetch_latest_quote.call_count == 1

    svc.clear_cache()
    q3 = svc.get_quote("JPM", "XNYS")
    assert q3.cached is False
    assert mock_provider.fetch_latest_quote.call_count == 2
