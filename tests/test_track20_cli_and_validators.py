"""Track 20 regression tests for CLI core commands and security validators."""

import argparse
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from src.cli_commands.core import list_predictions_command, predict_command
from src.security.validators import (
    SecurityValidationError,
    validate_model_filepath,
    validate_ohlc_integrity,
)


def test_predict_command_baseline_does_not_raise_unbound_forecaster(capsys):
    obs_df = pd.DataFrame(
        {
            "session_date": ["2026-01-05"],
            "exchange": ["XNYS"],
            "adj_close": [220.0],
        }
    )
    fake_record = {
        "prediction_id": "pred-base-1",
        "ticker": "JPM",
        "exchange": "XNYS",
        "currency": "USD",
        "horizon_type": "1_SESSION",
        "forecast_origin_session": "2026-01-05",
        "origin_price": 220.0,
        "target_session_date": "2026-01-06",
        "predicted_price": 220.0,
        "model_name": "PersistenceBaseline",
        "model_version": "1.0.0",
        "status": "PENDING",
    }
    mock_tracker = MagicMock()
    mock_tracker.record_prediction.return_value = fake_record

    args = argparse.Namespace(
        ticker="JPM",
        exchange="XNYS",
        horizon=1,
        model="baseline",
        explain=True,
    )
    with patch("src.data.db.get_observations", return_value=obs_df), patch(
        "src.evaluation.tracker.PredictionTracker", return_value=mock_tracker
    ):
        predict_command(args)

    out = capsys.readouterr().out
    assert "PersistenceBaseline" in out
    assert "Directional Win Prob" in out

    bad_horizon_args = argparse.Namespace(
        ticker="JPM", exchange="XNYS", horizon=0, model="baseline", explain=False
    )
    with patch("src.data.db.get_observations", return_value=obs_df):
        with pytest.raises(ValueError, match="Forecast horizon must be >= 1"):
            predict_command(bad_horizon_args)


def test_list_predictions_command_blocks_export_path_traversal():
    sample_df = pd.DataFrame(
        [
            {
                "ticker": "JPM",
                "model_name": "LinearRidge",
                "forecast_origin_session": "2026-01-05",
                "target_session_date": "2026-01-06",
                "predicted_price": 221.0,
                "actual_price": 222.0,
                "percentage_error": 0.45,
                "direction_correct": True,
                "status": "EVALUATED",
            }
        ]
    )
    args = argparse.Namespace(
        status=None,
        ticker="JPM",
        export="../../escape_predictions.csv",
    )
    with patch("src.data.db.get_predictions", return_value=sample_df):
        with pytest.raises(SecurityValidationError, match="Path traversal"):
            list_predictions_command(args)


def test_validate_ohlc_integrity_handles_object_dtype_corrupted_strings():
    df = pd.DataFrame(
        {
            "open": [100.0, "N/A", 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [99.0, 100.0, None],
            "close": [103.0, 104.0, 105.0],
            "volume": [1000, "bad", 2000],
            "adj_close": [103.0, 104.0, 105.0],
        }
    )
    cleaned, dropped = validate_ohlc_integrity(df, drop_invalid=True)
    assert dropped == 2
    assert len(cleaned) == 1
    assert float(cleaned["close"].iloc[0]) == 103.0

    with pytest.raises(SecurityValidationError, match="OHLC integrity violation"):
        validate_ohlc_integrity(df, drop_invalid=False)


@pytest.mark.parametrize("bad_path", ["", "   ", "models/bad\x00.joblib", "../escape.joblib"])
def test_validate_model_filepath_rejects_empty_null_and_traversal(bad_path: str):
    with pytest.raises(SecurityValidationError):
        validate_model_filepath(bad_path)
