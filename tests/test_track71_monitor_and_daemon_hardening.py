"""Track 71 regression tests for MarketMonitorService and EvaluationDaemon hardening."""

from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd
import pytest

from src.data.base_provider import BaseMarketDataProvider
from src.data.monitor import MarketMonitorService
from src.evaluation.daemon import EvaluationDaemon


class _FlakyQuoteProvider(BaseMarketDataProvider):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "FlakyProvider"

    def fetch_historical_data(
        self, ticker: str, exchange: str, start_date: str, end_date: str
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        return pd.DataFrame(), {}

    def fetch_corporate_actions(
        self, ticker: str, exchange: str, start_date: str, end_date: str
    ) -> pd.DataFrame:
        return pd.DataFrame()

    def fetch_latest_quote(self, ticker: str, exchange: str) -> Dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            return {
                "last_price": 0.0,
                "previous_close": None,
                "currency": None,
                "status": "ERROR",
                "provider": None,
                "note": None,
            }
        return {
            "last_price": 155.25,
            "previous_close": 154.0,
            "change": 1.25,
            "pct_change": 0.81,
            "currency": None,
            "status": "DELAYED",
            "provider": None,
            "note": None,
        }


def test_monitor_does_not_cache_error_quotes_and_coerces_none_fields():
    provider = _FlakyQuoteProvider()
    svc = MarketMonitorService(provider=provider, cache_ttl_seconds=60)

    q1 = svc.get_quote("AAPL", "XNYS")
    assert q1.latency_badge == "ERROR"
    assert q1.currency == "USD"
    assert q1.provider == "FlakyProvider"
    assert q1.note == ""
    assert q1.cached is False

    # Second call must re-query because ERROR quote was not cached
    q2 = svc.get_quote("AAPL", "XNYS")
    assert provider.calls == 2
    assert q2.last_price == 155.25
    assert q2.cached is False

    # Third call hits the cache for the valid positive quote
    q3 = svc.get_quote("AAPL", "XNYS")
    assert provider.calls == 2
    assert q3.cached is True


def test_monitor_rejects_bool_float_ttl_and_safe_float_rejects_bool():
    for bad_ttl in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="cache_ttl_seconds"):
            MarketMonitorService(cache_ttl_seconds=bad_ttl)  # type: ignore[arg-type]

    assert MarketMonitorService._safe_float(True, 0.0) == 0.0
    assert MarketMonitorService._safe_float(False, 5.0) == 5.0


def test_daemon_rejects_non_finite_or_bool_intervals_and_invalid_max_iterations(tmp_path: Path):
    db_path = tmp_path / "daemon.db"
    for bad_poll in (True, float("nan"), float("inf"), -5):
        with pytest.raises(ValueError, match="poll_interval_seconds"):
            EvaluationDaemon(db_path=db_path, poll_interval_seconds=bad_poll)  # type: ignore[arg-type]

    daemon = EvaluationDaemon(db_path=db_path, poll_interval_seconds=10)
    for bad_interval in (True, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError, match="interval_seconds"):
            daemon.run_loop(interval_seconds=bad_interval, max_iterations=1)  # type: ignore[arg-type]

    for bad_iters in (True, 0, -2, 1.5):
        with pytest.raises(ValueError, match="max_iterations"):
            daemon.run_loop(interval_seconds=0, max_iterations=bad_iters)  # type: ignore[arg-type]
