"""Regression tests for Track 10: YahooFinanceProvider Monotonic TTL Caching &
Input Validation, plus backup_database() Path-Traversal Hardening.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.data.db import backup_database, init_db
from src.data.yfinance_provider import YahooFinanceProvider
from src.security.validators import SecurityValidationError


def test_yfinance_provider_caches_quotes_and_history_with_defensive_copies() -> None:
    """Verify repeated quote & history queries hit yf.Ticker only once within TTL."""
    provider = YahooFinanceProvider(quote_ttl_seconds=60, history_ttl_seconds=300)

    mock_ticker = MagicMock()
    mock_ticker.fast_info.last_price = 215.50
    mock_ticker.fast_info.previous_close = 212.00
    mock_ticker.fast_info.currency = "USD"

    hist_idx = pd.to_datetime(["2025-01-02", "2025-01-03"])
    mock_ticker.history.return_value = pd.DataFrame(
        {
            "Open": [210.0, 212.0],
            "High": [214.0, 216.0],
            "Low": [209.0, 211.0],
            "Close": [212.0, 215.5],
            "Adj Close": [212.0, 215.5],
            "Volume": [1_000_000, 1_200_000],
        },
        index=pd.Index(hist_idx, name="Date"),
    )

    with patch("yfinance.Ticker", return_value=mock_ticker) as mock_ctor:
        q1 = provider.fetch_latest_quote("JPM", "XNYS")
        q1["last_price"] = -999.0  # Mutate caller dict
        q2 = provider.fetch_latest_quote("JPM", "XNYS")

        assert mock_ctor.call_count == 1
        assert q2["last_price"] == 215.50

        df1, _ = provider.fetch_historical_data("JPM", "XNYS", "2025-01-01", "2025-01-10")
        df1.loc[0, "close"] = -1.0  # Mutate caller DataFrame
        df2, _ = provider.fetch_historical_data("JPM", "XNYS", "2025-01-01", "2025-01-10")

        assert mock_ctor.call_count == 2  # Only 1 additional call for history
        assert float(df2.loc[0, "close"]) == 212.0


def test_yfinance_provider_does_not_cache_errors_and_validates_inputs() -> None:
    """Verify unavailable error quotes are not cached and malformed inputs fail closed."""
    provider = YahooFinanceProvider(quote_ttl_seconds=60)

    with pytest.raises(SecurityValidationError):
        provider.fetch_latest_quote("BAD;TICKER", "XNYS")
    with pytest.raises(SecurityValidationError):
        provider.fetch_latest_quote("JPM", "INVALID")
    with pytest.raises(SecurityValidationError):
        provider.fetch_historical_data("JPM", "XNYS", "not-a-date", "2025-01-10")

    bad_ticker = MagicMock()
    type(bad_ticker.fast_info).last_price = property(lambda self: (_ for _ in ()).throw(RuntimeError("network")))

    with patch("yfinance.Ticker", return_value=bad_ticker) as mock_ctor:
        err1 = provider.fetch_latest_quote("JPM", "XNYS")
        err2 = provider.fetch_latest_quote("JPM", "XNYS")
        assert err1["status"] == "UNAVAILABLE"
        assert err2["status"] == "UNAVAILABLE"
        assert mock_ctor.call_count == 2  # Never cached error responses


def test_backup_database_blocks_path_traversal(tmp_path: Path) -> None:
    """Verify backup_database rejects '..' traversal and destinations escaping base_dir."""
    src_db = tmp_path / "source.db"
    init_db(src_db)

    evil_dest = tmp_path / "backups" / ".." / "escape.db"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        backup_database(destination_path=evil_dest, db_path=src_db)

    allowed_dir = tmp_path / "approved_backups"
    allowed_dir.mkdir()
    outside_dest = tmp_path / "outside.db"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        backup_database(destination_path=outside_dest, db_path=src_db, base_dir=allowed_dir)
