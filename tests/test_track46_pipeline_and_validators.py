"""Track 46 regression tests: DataPipeline normalization & security validator edge cases."""

from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd
import pytest

from src.data.base_provider import BaseMarketDataProvider
from src.data.db import get_observations
from src.data.pipeline import DataPipeline
from src.security.validators import (
    SecurityValidationError,
    assert_finite_number,
    mask_secret,
    validate_api_key,
)


class _StubProvider(BaseMarketDataProvider):
    @property
    def name(self) -> str:
        return "StubProvider"

    def fetch_historical_data(
        self, ticker: str, exchange: str, start_date: str, end_date: str
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df = pd.DataFrame(
            {
                "ticker": [ticker, ticker],
                "exchange": [exchange, exchange],
                "session_date": ["2024-01-08", "2024-01-09"],
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.5, 102.5],
                "adj_close": [101.0, 102.0],
                "volume": [10000, 12000],
                "data_status": ["END_OF_DAY", "END_OF_DAY"],
                "provider": [self.name, self.name],
            }
        )
        return df, {"stub": True}

    def fetch_corporate_actions(self, ticker: str, exchange: str) -> pd.DataFrame:
        return pd.DataFrame(columns=["action_date", "action_type", "value"])

    def fetch_latest_quote(self, ticker: str, exchange: str) -> Dict[str, Any]:
        return {"ticker": ticker, "exchange": exchange, "last_price": 102.5}


def test_sync_stock_normalizes_lowercase_ticker_and_exchange(tmp_path: Path) -> None:
    """Lowercase/whitespace ticker and exchange must normalize to canonical uppercase without KeyError."""
    db_file = tmp_path / "track46.db"
    pipeline = DataPipeline(provider=_StubProvider(), db_path=db_file)

    result = pipeline.sync_stock(
        ticker="  jpm ",
        exchange=" xnys ",
        start_date="2024-01-01",
        end_date="2024-01-31",
    )
    assert result["status"] == "SUCCESS"
    assert result["ticker"] == "JPM"
    assert result["exchange"] == "XNYS"
    assert result["sessions_synced"] == 2

    saved = get_observations("JPM", db_path=db_file)
    assert len(saved) == 2


def test_clean_and_validate_data_guards_missing_session_date_and_out_of_bounds(tmp_path: Path) -> None:
    """Missing session_date raises SecurityValidationError; out-of-calendar dates degrade safely."""
    pipeline = DataPipeline(provider=_StubProvider(), db_path=tmp_path / "t46_clean.db")

    bad_df = pd.DataFrame({"open": [10.0], "high": [11.0], "low": [9.0], "close": [10.5]})
    with pytest.raises(SecurityValidationError, match="session_date"):
        pipeline.clean_and_validate_data(bad_df, exchange="XNYS")

    # Date far in the future beyond exchange_calendars bounds must not crash ingestion
    future_df = pd.DataFrame(
        {
            "session_date": ["2099-01-02"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.5],
            "adj_close": [100.5],
            "volume": [1000],
        }
    )
    cleaned, missing = pipeline.clean_and_validate_data(future_df, exchange="xnys")
    assert len(cleaned) == 1
    assert missing == []


def test_security_validators_reject_bool_crlf_and_negative_mask() -> None:
    """Reject bool in assert_finite_number, trailing CRLF in validate_api_key, and negative visible_chars."""
    with pytest.raises(SecurityValidationError, match="not bool"):
        assert_finite_number(True, "flag")
    with pytest.raises(SecurityValidationError, match="not bool"):
        assert_finite_number(False, "flag")

    with pytest.raises(SecurityValidationError, match="Control characters"):
        validate_api_key("validkey123456\n")
    with pytest.raises(SecurityValidationError, match="Control characters"):
        validate_api_key("validkey123456\r\n")
    with pytest.raises(SecurityValidationError, match="must be a string"):
        validate_api_key(1234567890)  # type: ignore[arg-type]

    assert mask_secret("1234567890abcdef", visible_chars=0) == "*" * 16
    with pytest.raises(ValueError, match="visible_chars must be >= 0"):
        mask_secret("1234567890abcdef", visible_chars=-1)
