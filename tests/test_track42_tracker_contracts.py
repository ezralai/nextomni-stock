"""Track 42 regression tests for PredictionTracker audit recording and non-finite reconciliation."""

from pathlib import Path
from unittest.mock import MagicMock
import pandas as pd
import pytest

from src.data.db import init_db, upsert_stock
from src.evaluation.tracker import PredictionTracker
from src.security.validators import SecurityValidationError


def test_record_prediction_enforces_horizon_date_and_interval_contracts(tmp_path: Path):
    db_path = tmp_path / "tracker_track42.db"
    init_db(db_path)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_path)

    tracker = PredictionTracker(provider=MagicMock(), db_path=db_path)

    base_kwargs = dict(
        ticker="JPM",
        exchange="XNYS",
        forecast_origin_session="2025-01-06",
        origin_price=220.0,
        horizon_sessions=1,
        target_session_date="2025-01-07",
        predicted_price=222.0,
        model_name="LinearRidge",
        model_version="1.0.0",
    )

    with pytest.raises(SecurityValidationError, match="horizon_sessions"):
        tracker.record_prediction(**{**base_kwargs, "horizon_sessions": 0})

    with pytest.raises(SecurityValidationError, match="strictly after"):
        tracker.record_prediction(**{**base_kwargs, "target_session_date": "2025-01-06"})

    with pytest.raises(SecurityValidationError, match="lower_bound"):
        tracker.record_prediction(**{**base_kwargs, "lower_bound": 230.0, "upper_bound": 215.0})

    with pytest.raises(SecurityValidationError, match="lower_bound"):
        tracker.record_prediction(**{**base_kwargs, "lower_bound": float("nan"), "upper_bound": 225.0})

    with pytest.raises(SecurityValidationError, match="confidence_level"):
        tracker.record_prediction(**{**base_kwargs, "confidence_level": 1.2})


def test_evaluate_pending_treats_non_finite_actual_price_as_awaiting(tmp_path: Path):
    db_path = tmp_path / "tracker_inf_track42.db"
    init_db(db_path)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_path)

    mock_provider = MagicMock()
    mock_provider.name = "MockProvider"
    mock_provider.fetch_historical_data.return_value = (
        pd.DataFrame(
            {
                "ticker": ["JPM"],
                "exchange": ["XNYS"],
                "session_date": ["2025-01-07"],
                "open": [220.0],
                "high": [222.0],
                "low": [219.0],
                "close": [221.0],
                "adj_close": [float("inf")],
                "volume": [1000000],
                "data_status": ["END_OF_DAY"],
                "provider": ["MockProvider"],
            }
        ),
        {},
    )

    tracker = PredictionTracker(provider=mock_provider, db_path=db_path)
    tracker.record_prediction(
        ticker="JPM",
        exchange="XNYS",
        forecast_origin_session="2025-01-06",
        origin_price=220.0,
        horizon_sessions=1,
        target_session_date="2025-01-07",
        predicted_price=222.0,
        model_name="LinearRidge",
        model_version="1.0.0",
    )

    summary = tracker.evaluate_pending_predictions()
    assert summary["evaluated"] == 0
    assert summary["awaiting"] == 1
