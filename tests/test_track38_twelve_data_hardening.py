"""Track 38 regression tests for TwelveDataProvider validation, failover telemetry, float volume, and TTL cache."""

from unittest.mock import MagicMock, patch
import pytest

from src.data.rate_limiter import ProviderQuotaTracker
from src.data.twelve_data_provider import TwelveDataProvider
from src.security.validators import SecurityValidationError


def test_twelve_data_validates_inputs_and_records_json_error_failover():
    tracker = ProviderQuotaTracker("TwelveDataTrack38", max_requests_per_minute=8)
    mock_fb = MagicMock()
    mock_fb.fetch_latest_quote.return_value = {"ticker": "JPM", "last_price": 200.0, "status": "DELAYED_15MIN"}

    provider = TwelveDataProvider(
        api_key="secret_key_track38",
        fallback_provider=mock_fb,
        quota_tracker=tracker,
    )

    with pytest.raises(SecurityValidationError):
        provider.fetch_latest_quote("../EVIL", "XNYS")
    with pytest.raises(SecurityValidationError):
        provider.fetch_latest_quote("JPM", "BADMIC")

    err_resp = MagicMock()
    err_resp.status_code = 200
    err_resp.json.return_value = {
        "code": 429,
        "status": "error",
        "message": "Quota exceeded for secret_key_track38",
    }
    with patch("requests.get", return_value=err_resp):
        q = provider.fetch_latest_quote("JPM", "XNYS")

    assert tracker.get_telemetry().failover_count == 1
    assert "secret_key_track38" not in q["note"]
    assert "***" in q["note"]


def test_twelve_data_parses_float_volume_and_honors_optional_ttl_cache():
    with pytest.raises(ValueError, match="quote_ttl_seconds"):
        TwelveDataProvider(api_key="k", quote_ttl_seconds=-1)

    tracker = ProviderQuotaTracker("TwelveDataTrack38Cache", max_requests_per_minute=8)
    provider = TwelveDataProvider(
        api_key="k",
        fallback_provider=MagicMock(),
        quota_tracker=tracker,
        quote_ttl_seconds=30,
    )
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "close": "225.50",
        "previous_close": "224.00",
        "change": "1.50",
        "percent_change": "0.67",
        "volume": "8540000.0",
    }
    with patch("requests.get", return_value=ok_resp) as mock_get:
        q1 = provider.fetch_latest_quote("JPM", "XNYS")
        q2 = provider.fetch_latest_quote("JPM", "XNYS")
        assert q1["volume"] == 8540000
        assert q2["last_price"] == 225.50
        assert mock_get.call_count == 1

        provider.clear_cache()
        provider.fetch_latest_quote("JPM", "XNYS")
        assert mock_get.call_count == 2
