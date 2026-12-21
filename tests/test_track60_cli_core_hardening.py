"""Track 60 regression tests: CLI sync --all NO_DATA resilience, weekend horizon, and microstructure predict."""

import argparse
from unittest.mock import MagicMock
import pandas as pd
import pytest

import src.cli_commands.core as cli_core


def test_sync_command_all_handles_no_data_without_key_error(monkeypatch, capsys) -> None:
    """sync_command --all must not raise KeyError when sync_stock returns NO_DATA without count key."""
    fake_pipeline = MagicMock()
    fake_pipeline.sync_stock.return_value = {
        "ticker": "JPM",
        "exchange": "XNYS",
        "status": "NO_DATA",
        "sessions_synced": 0,
        "missing_calendar_sessions": [],
    }
    monkeypatch.setattr(cli_core, "DataPipeline", lambda: fake_pipeline)
    monkeypatch.setattr(cli_core, "INITIAL_TICKERS", {"XNYS": ["JPM"]})

    args = argparse.Namespace(all=True, start="2025-01-01", end="2025-01-10")
    cli_core.sync_command(args)
    out = capsys.readouterr().out
    assert "Synced 0 sessions" in out
    assert "Missing calendar sessions: 0" in out


def test_predict_command_resolves_multi_session_horizon_past_weekend_and_rejects_nan_price(
    monkeypatch, capsys
) -> None:
    """predict_command advances 5 trading sessions past a Saturday origin and rejects NaN origin_price."""
    recorded = {}

    class _StubTracker:
        def record_prediction(self, **kwargs):
            recorded.update(kwargs)
            return {
                "prediction_id": "p-t60",
                "ticker": kwargs["ticker"],
                "exchange": kwargs["exchange"],
                "currency": "USD",
                "horizon_type": "5_SESSIONS",
                "forecast_origin_session": kwargs["forecast_origin_session"],
                "origin_price": kwargs["origin_price"],
                "target_session_date": kwargs["target_session_date"],
                "predicted_price": kwargs["predicted_price"],
                "model_name": kwargs["model_name"],
                "model_version": kwargs["model_version"],
                "status": "PENDING",
            }

    # 2024-01-06 is Saturday -> 5th NYSE session = 2024-01-12 (Friday)
    weekend_df = pd.DataFrame(
        {"session_date": ["2024-01-06"], "exchange": ["XNYS"], "adj_close": [170.0]}
    )
    monkeypatch.setattr("src.data.db.get_observations", lambda ticker: weekend_df)
    monkeypatch.setattr("src.evaluation.tracker.PredictionTracker", _StubTracker)

    args = argparse.Namespace(ticker="JPM", exchange="XNYS", horizon=5, model="baseline", explain=False)
    cli_core.predict_command(args)
    assert recorded["target_session_date"] == "2024-01-12"

    # NaN origin price must raise ValueError instead of slipping past <= 0
    nan_df = pd.DataFrame(
        {"session_date": ["2024-01-08"], "exchange": ["XNYS"], "adj_close": [float("nan")]}
    )
    monkeypatch.setattr("src.data.db.get_observations", lambda ticker: nan_df)
    with pytest.raises(ValueError, match="Invalid non-positive origin price"):
        cli_core.predict_command(args)
