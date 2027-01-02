"""Track 126: Hardening src/data/pipeline.py, src/data/monitor.py, & src/data/session_status.py."""

from pathlib import Path
from unittest.mock import MagicMock
import pandas as pd
import pytest

from src.data.monitor import MarketMonitorService
from src.data.pipeline import DataPipeline
from src.data.session_status import ExchangeSessionEngine


class TestPipelineHardening:
    """Verify malformed session_date filtering and corporate-actions failover in DataPipeline."""

    def test_clean_and_validate_drops_malformed_session_dates(self, tmp_path: Path) -> None:
        pipeline = DataPipeline(db_path=tmp_path / "pipe_dates.db")
        df = pd.DataFrame(
            {
                "session_date": ["2025-01-02", "BAD_DATE", "2025/01/03", "2025-01-03"],
                "open": [100.0, 101.0, 102.0, 101.0],
                "high": [102.0, 103.0, 104.0, 103.0],
                "low": [99.0, 100.0, 101.0, 100.0],
                "close": [101.0, 102.0, 103.0, 102.0],
                "adj_close": [101.0, 102.0, 103.0, 102.0],
                "volume": [1000, 1000, 1000, 1000],
            }
        )
        cleaned, _ = pipeline.clean_and_validate_data(df, "XNYS")
        assert list(cleaned["session_date"]) == ["2025-01-02", "2025-01-03"]

    def test_sync_stock_survives_corporate_actions_error(self, tmp_path: Path) -> None:
        provider = MagicMock()
        provider.name = "MockProvider"
        ohlcv = pd.DataFrame(
            {
                "ticker": ["AAPL", "AAPL"],
                "exchange": ["XNYS", "XNYS"],
                "session_date": ["2025-01-02", "2025-01-03"],
                "open": [180.0, 181.0],
                "high": [182.0, 183.0],
                "low": [179.0, 180.0],
                "close": [181.0, 182.0],
                "adj_close": [181.0, 182.0],
                "volume": [1_000_000, 1_100_000],
                "data_status": ["FINAL", "FINAL"],
                "provider": ["MockProvider", "MockProvider"],
            }
        )
        provider.fetch_historical_data.return_value = (ohlcv, {"ok": True})
        provider.fetch_corporate_actions.side_effect = RuntimeError("Actions endpoint 503")

        pipeline = DataPipeline(provider=provider, db_path=tmp_path / "pipe_actions.db")
        res = pipeline.sync_stock("AAPL", "XNYS", "2025-01-02", "2025-01-03")
        assert res["status"] == "SUCCESS"
        assert res["sessions_synced"] == 2
        assert res["corporate_actions_synced"] == 0


class TestMonitorAndSessionHardening:
    """Verify bare-string guard, non-dict quote fallback, and NaT rejection."""

    def test_monitor_rejects_bare_string_tickers_and_handles_non_dict_quote(self) -> None:
        provider = MagicMock()
        provider.name = "MockProvider"
        provider.fetch_latest_quote.return_value = None
        svc = MarketMonitorService(provider=provider, cache_ttl_seconds=60)

        with pytest.raises(ValueError, match="bare string"):
            svc.get_multi_quotes(tickers="AAPL")  # type: ignore[arg-type]

        quote = svc.get_quote("AAPL", "XNYS")
        assert quote.latency_badge == "ERROR"
        assert quote.cached is False
        # Error quote must not be cached
        assert ("AAPL", "XNYS") not in svc._cache

    def test_session_engine_rejects_nat_as_of(self) -> None:
        with pytest.raises(ValueError, match="NaT"):
            ExchangeSessionEngine.get_status("XNYS", as_of=pd.NaT)  # type: ignore[arg-type]
