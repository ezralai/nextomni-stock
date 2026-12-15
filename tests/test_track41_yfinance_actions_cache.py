"""Track 41 regression tests for YahooFinanceProvider corporate-actions TTL caching and validation."""

from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.data.yfinance_provider import YahooFinanceProvider
from src.security.validators import SecurityValidationError


def test_yfinance_corporate_actions_validation_caching_and_non_finite_filtering():
    provider = YahooFinanceProvider(quote_ttl_seconds=30, history_ttl_seconds=300)

    with pytest.raises(SecurityValidationError):
        provider.fetch_corporate_actions("../EVIL", "XNYS")
    with pytest.raises(SecurityValidationError):
        provider.fetch_corporate_actions("JPM", "INVALID")
    with pytest.raises(ValueError, match="cannot be after"):
        provider.fetch_historical_data("JPM", "XNYS", "2025-06-01", "2025-01-01")

    mock_ticker = MagicMock()
    mock_ticker.dividends = pd.Series(
        [1.25, float("nan")],
        index=pd.to_datetime(["2025-01-15", "2025-02-15"]),
    )
    mock_ticker.splits = pd.Series(
        [2.0, float("inf")],
        index=pd.to_datetime(["2025-03-01", "2025-04-01"]),
    )

    with patch("src.data.yfinance_provider.yf.Ticker", return_value=mock_ticker) as mock_yf:
        df1 = provider.fetch_corporate_actions("JPM", "XNYS")
        assert len(df1) == 2
        assert list(df1["action_type"]) == ["DIVIDEND", "SPLIT"]
        assert mock_yf.call_count == 1

        # Mutate returned frame to verify defensive copy from cache
        df1.loc[0, "value"] = -999.0
        df2 = provider.fetch_corporate_actions("JPM", "XNYS")
        assert mock_yf.call_count == 1
        assert float(df2.loc[0, "value"]) == 1.25

        provider.clear_cache()
        provider.fetch_corporate_actions("JPM", "XNYS")
        assert mock_yf.call_count == 2
