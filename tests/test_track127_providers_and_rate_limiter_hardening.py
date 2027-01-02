"""Track 127: Hardening TwelveDataProvider and YahooFinanceProvider."""

from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd

from src.data.twelve_data_provider import TwelveDataProvider
from src.data.yfinance_provider import YahooFinanceProvider


class TestTwelveDataHardening:
    """Verify non-mutating fallback copies and corrupt optional field resilience."""

    def test_fallback_does_not_mutate_shared_dict(self) -> None:
        shared_quote = {"ticker": "AAPL", "last_price": 180.0, "status": "DELAYED"}
        fb = MagicMock()
        fb.fetch_latest_quote.return_value = shared_quote
        provider = TwelveDataProvider(api_key="", fallback_provider=fb)

        res = provider.fetch_latest_quote("AAPL", "XNYS")
        assert "note" in res
        assert "note" not in shared_quote

    def test_corrupt_optional_ohlv_fields_do_not_abort_valid_live_quote(self) -> None:
        fb = MagicMock()
        provider = TwelveDataProvider(api_key="test-key", fallback_provider=fb)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "close": "185.50",
            "previous_close": "184.00",
            "open": "N/A",
            "high": "inf",
            "low": None,
            "volume": "NaN",
            "currency": "USD",
        }
        with patch("src.data.twelve_data_provider.requests.get", return_value=mock_resp):
            quote = provider.fetch_latest_quote("AAPL", "XNYS")

        assert quote["provider"] == "TwelveData"
        assert quote["last_price"] == 185.50
        assert quote["open"] is None
        assert quote["high"] is None
        assert quote["volume"] is None
        fb.fetch_latest_quote.assert_not_called()


class TestYahooFinanceHardening:
    """Verify fast_info exception capture and inf-volume sanitization."""

    def test_fetch_latest_quote_catches_fast_info_exception(self) -> None:
        provider = YahooFinanceProvider(quote_ttl_seconds=0)
        mock_ticker = MagicMock()
        type(mock_ticker).fast_info = property(lambda self: (_ for _ in ()).throw(RuntimeError("Yahoo 502")))
        with patch("src.data.yfinance_provider.yf.Ticker", return_value=mock_ticker):
            quote = provider.fetch_latest_quote("AAPL", "XNYS")

        assert quote["status"] == "UNAVAILABLE"
        assert "Yahoo 502" in quote["error"]

    def test_fetch_historical_data_filters_inf_volume_without_crashing(self) -> None:
        provider = YahooFinanceProvider(history_ttl_seconds=0)
        hist = pd.DataFrame(
            {
                "Open": [100.0, 101.0],
                "High": [102.0, 103.0],
                "Low": [99.0, 100.0],
                "Close": [101.0, 102.0],
                "Adj Close": [101.0, 102.0],
                "Volume": [1_000_000.0, np.inf],
            },
            index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
        )
        hist.index.name = "Date"
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        with patch("src.data.yfinance_provider.yf.Ticker", return_value=mock_ticker):
            df, _ = provider.fetch_historical_data("AAPL", "XNYS", "2025-01-02", "2025-01-03")

        assert len(df) == 1
        assert df["session_date"].iloc[0] == "2025-01-02"
        assert int(df["volume"].iloc[0]) == 1_000_000
