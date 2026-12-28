"""Track 70 regression tests for PredictionTracker and WalkForwardValidator hardening."""

from pathlib import Path
import sqlite3
import pandas as pd
import pytest

from src.config import STATUS_FAILED
from src.data.db import get_predictions, upsert_stock
from src.evaluation.tracker import PredictionTracker
from src.evaluation.validation import WalkForwardValidator
from src.security.validators import SecurityValidationError


def test_tracker_rejects_bool_float_horizon_non_positive_bounds_and_blank_model(tmp_path: Path):
    db_path = tmp_path / "tracker.db"
    tracker = PredictionTracker(db_path=db_path)

    for bad_horizon in (True, False, 1.5):
        with pytest.raises(SecurityValidationError, match="horizon_sessions"):
            tracker.record_prediction(
                ticker="AAPL",
                exchange="XNYS",
                forecast_origin_session="2025-01-02",
                origin_price=150.0,
                horizon_sessions=bad_horizon,  # type: ignore[arg-type]
                target_session_date="2025-01-03",
                predicted_price=151.0,
                model_name="linear",
                model_version="1.0",
            )

    with pytest.raises(SecurityValidationError, match="lower_bound"):
        tracker.record_prediction(
            ticker="AAPL",
            exchange="XNYS",
            forecast_origin_session="2025-01-02",
            origin_price=150.0,
            horizon_sessions=1,
            target_session_date="2025-01-03",
            predicted_price=151.0,
            model_name="linear",
            model_version="1.0",
            lower_bound=-5.0,
            upper_bound=160.0,
        )

    with pytest.raises(SecurityValidationError, match="model_name"):
        tracker.record_prediction(
            ticker="AAPL",
            exchange="XNYS",
            forecast_origin_session="2025-01-02",
            origin_price=150.0,
            horizon_sessions=1,
            target_session_date="2025-01-03",
            predicted_price=151.0,
            model_name="   ",
            model_version="1.0",
        )


def test_tracker_marks_corrupt_prediction_row_failed_without_crashing_batch(tmp_path: Path):
    db_path = tmp_path / "corrupt_tracker.db"
    tracker = PredictionTracker(db_path=db_path)
    upsert_stock("AAPL", "XNYS", "Apple Inc.", "USD", "America/New_York", db_path=db_path)
    rec = tracker.record_prediction(
        ticker="AAPL",
        exchange="XNYS",
        forecast_origin_session="2025-01-02",
        origin_price=150.0,
        horizon_sessions=1,
        target_session_date="2025-01-03",
        predicted_price=151.0,
        model_name="linear",
        model_version="1.0",
    )

    # Simulate legacy/corrupt non-positive origin_price in SQLite
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE predictions SET origin_price = 0.0 WHERE prediction_id = ?",
            (rec["prediction_id"],),
        )
        conn.commit()
    finally:
        conn.close()

    summary = tracker.evaluate_pending_predictions()
    assert summary["failed"] == 1
    assert summary["evaluated"] == 0
    preds = get_predictions(ticker="AAPL", db_path=db_path)
    assert preds.iloc[0]["status"] == STATUS_FAILED


def test_walk_forward_validator_rejects_bool_float_params_and_invalid_alpha():
    for bad_min in (True, 15.5):
        with pytest.raises(ValueError, match="min_train_sessions"):
            WalkForwardValidator(min_train_sessions=bad_min)  # type: ignore[arg-type]

    for bad_step in (True, 1.5):
        with pytest.raises(ValueError, match="step_size"):
            WalkForwardValidator(min_train_sessions=20, step_size=bad_step)  # type: ignore[arg-type]

    validator = WalkForwardValidator(min_train_sessions=20, step_size=1)
    df = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-02", periods=30, freq="B").strftime("%Y-%m-%d"),
            "adj_close": [100.0 + i for i in range(30)],
            "volume": [100_000] * 30,
        }
    )

    for bad_horizon in (True, 1.5):
        with pytest.raises(ValueError, match="horizon_sessions"):
            validator.evaluate(df, horizon_sessions=bad_horizon)  # type: ignore[arg-type]

    for bad_alpha in (True, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            validator.evaluate(df, horizon_sessions=1, alpha=bad_alpha)  # type: ignore[arg-type]
