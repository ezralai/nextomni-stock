"""Track 27 regression tests for modular CLI analytics_ops commands and horizon_type mapping."""

import argparse
from unittest.mock import patch
import pandas as pd
import pytest

from src import cli
from src.cli_commands.analytics_ops import (
    _normalize_horizon_type,
    calibration_report_command,
    ic_drift_command,
    portfolio_command,
)


def test_normalize_horizon_type_maps_to_canonical_sqlite_labels():
    assert _normalize_horizon_type(None) is None
    assert _normalize_horizon_type(1) == "1_SESSION"
    assert _normalize_horizon_type(5) == "5_SESSIONS"
    assert _normalize_horizon_type(21) == "21_SESSIONS"
    with pytest.raises(ValueError, match="Horizon must be >= 1"):
        _normalize_horizon_type(0)


def test_ic_drift_and_calibration_query_canonical_horizon_type():
    empty_df = pd.DataFrame()
    with patch("src.data.db.get_predictions", return_value=empty_df) as mock_get:
        ic_drift_command(argparse.Namespace(ticker="JPM", horizon=5, window=20, json=True))
        mock_get.assert_called_once_with(ticker="JPM", horizon_type="5_SESSIONS", status="EVALUATED")

    with patch("src.data.db.get_predictions", return_value=empty_df) as mock_get:
        calibration_report_command(argparse.Namespace(ticker="JPM", horizon=1, confidence=0.80, json=True))
        mock_get.assert_called_once_with(ticker="JPM", horizon_type="1_SESSION", status="EVALUATED")


def test_analytics_ops_input_validation_and_cli_reexports():
    with pytest.raises(ValueError, match="max_weight"):
        portfolio_command(argparse.Namespace(exchange=None, horizon=5, mode="max_sharpe", max_weight=1.5, json=True))

    with pytest.raises(ValueError, match="confidence"):
        calibration_report_command(argparse.Namespace(ticker=None, horizon=None, confidence=1.0, json=True))

    for name in (
        "risk_report_command",
        "vacuum_db_command",
        "prune_db_command",
        "backtest_command",
        "system_health_command",
        "screen_command",
        "ic_drift_command",
        "portfolio_command",
        "calibration_report_command",
    ):
        assert hasattr(cli, name), f"src.cli missing re-export {name}"
