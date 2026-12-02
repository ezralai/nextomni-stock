"""Regression tests for Track 5: TwelveData header auth & secret redaction,
shared quota tracking, MarketMonitorService input validation, and PredictionTracker
validation + SQL filtering + batch deduplication.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.data.db import get_unresolved_predictions, init_db, upsert_stock
from src.data.monitor import MarketMonitorService
from src.data.rate_limiter import get_quota_tracker
from src.data.twelve_data_provider import TwelveDataProvider
from src.evaluation.tracker import PredictionTracker
from src.security.validators import SecurityValidationError


def test_twelve_data_uses_header_auth_and_redacts_secret_on_error() -> None:
    """Verify API key is sent in Authorization header (never URL) and redacted from error notes."""
    secret_key = "super_secret_twelve_data_key_999"
    mock_fb = MagicMock()
    mock_fb.name = "MockYahoo"
    mock_fb.fetch_latest_quote.return_value = {"last_price": 100.0, "provider": "MockYahoo"}

    tracker = get_quota_tracker("TwelveData")
    tracker.reset()

    provider = TwelveDataProvider(api_key=secret_key, fallback_provider=mock_fb)

    # 1. Successful request uses Authorization header and clean URL
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"close": "210.5", "previous_close": "208.0", "currency": "USD"}

    with patch("requests.get", return_value=mock_resp) as mock_get:
        quote = provider.fetch_latest_quote("JPM", "XNYS")
        assert quote["last_price"] == 210.5
        args, kwargs = mock_get.call_args
        assert secret_key not in args[0]
        assert kwargs["params"] == {"symbol": "JPM"}
        assert kwargs["headers"]["Authorization"] == f"apikey {secret_key}"

    # 2. Exception containing the secret key is redacted in fallback note
    with patch("requests.get", side_effect=RuntimeError(f"Connection failed for {secret_key}")):
        fb_quote = provider.fetch_latest_quote("JPM", "XNYS")
        assert secret_key not in fb_quote["note"]
        assert "***" in fb_quote["note"]

    tracker.reset()


def test_twelve_data_instances_share_singleton_quota_tracker() -> None:
    """Verify separate TwelveDataProvider instances share the process-wide TwelveData quota tracker."""
    tracker = get_quota_tracker("TwelveData")
    tracker.reset()

    p1 = TwelveDataProvider(api_key="k1")
    p2 = TwelveDataProvider(api_key="k2")
    assert p1.quota_tracker is tracker
    assert p2.quota_tracker is tracker

    assert p1._check_rate_limit() is True
    assert p2.quota_tracker.get_telemetry().requests_last_minute == 1

    tracker.reset()


def test_market_monitor_validates_ticker_and_exchange() -> None:
    """Verify MarketMonitorService.get_quote rejects malformed tickers and exchanges."""
    svc = MarketMonitorService(provider=MagicMock())
    with pytest.raises(SecurityValidationError):
        svc.get_quote("JPM; DROP TABLE stocks;", "XNYS")
    with pytest.raises(SecurityValidationError):
        svc.get_quote("JPM", "INVALID_MIC")


def test_prediction_tracker_input_validation_and_batch_deduplication(tmp_path: Path) -> None:
    """Verify PredictionTracker validates inputs and deduplicates (ticker, target_date) fetches."""
    db_file = tmp_path / "tracker_track5.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_file)

    mock_provider = MagicMock()
    mock_provider.name = "MockProvider"
    mock_provider.fetch_historical_data.return_value = (
        pd.DataFrame(
            {
                "ticker": ["JPM"],
                "exchange": ["XNYS"],
                "session_date": ["2025-01-10"],
                "open": [200.0],
                "high": [205.0],
                "low": [199.0],
                "close": [204.0],
                "adj_close": [204.0],
                "volume": [1_000_000],
                "data_status": ["END_OF_DAY"],
                "provider": ["MockProvider"],
            }
        ),
        {},
    )

    tracker = PredictionTracker(provider=mock_provider, db_path=db_file)

    # Validation checks
    with pytest.raises(SecurityValidationError):
        tracker.record_prediction("BAD;TICKER", "XNYS", "2025-01-09", 200.0, 1, "2025-01-10", 202.0, "M", "1.0")
    with pytest.raises(SecurityValidationError):
        tracker.record_prediction("JPM", "XNYS", "not-a-date", 200.0, 1, "2025-01-10", 202.0, "M", "1.0")
    with pytest.raises(SecurityValidationError):
        tracker.record_prediction("JPM", "XNYS", "2025-01-09", float("nan"), 1, "2025-01-10", 202.0, "M", "1.0")

    # Record 3 predictions sharing the exact same (ticker, target_date)
    for model_name in ["Linear", "HistGB", "Stacking"]:
        tracker.record_prediction(
            ticker="JPM",
            exchange="XNYS",
            forecast_origin_session="2025-01-09",
            origin_price=200.0,
            horizon_sessions=1,
            target_session_date="2025-01-10",
            predicted_price=203.0,
            model_name=model_name,
            model_version="1.0.0",
        )

    assert len(get_unresolved_predictions(db_path=db_file)) == 3

    summary = tracker.evaluate_pending_predictions()
    assert summary["evaluated"] == 3
    # Provider fetched historical data ONLY ONCE for all 3 predictions sharing (JPM, 2025-01-10)
    assert mock_provider.fetch_historical_data.call_count == 1
    assert len(get_unresolved_predictions(db_path=db_file)) == 0
