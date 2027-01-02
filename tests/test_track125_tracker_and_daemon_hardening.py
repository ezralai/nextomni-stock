"""Track 125: Hardening src/evaluation/tracker.py & src/evaluation/daemon.py."""

from contextlib import closing
from pathlib import Path
import pytest

from src.data.db import get_connection, upsert_stock
from src.evaluation.daemon import EvaluationDaemon
from src.evaluation.tracker import PredictionTracker
from src.security.validators import SecurityValidationError


class TestTrackerHardening:
    """Verify bool-input rejection and corrupt SQLite row resilience in PredictionTracker."""

    def test_record_prediction_rejects_bool_prices_bounds_and_confidence(self, tmp_path: Path) -> None:
        db_path = tmp_path / "tracker_bool.db"
        tracker = PredictionTracker(db_path=db_path)
        base_kwargs = dict(
            ticker="AAPL",
            exchange="XNYS",
            forecast_origin_session="2025-01-02",
            origin_price=180.0,
            horizon_sessions=1,
            target_session_date="2025-01-03",
            predicted_price=182.0,
            model_name="linear",
            model_version="v1",
        )
        with pytest.raises(SecurityValidationError):
            tracker.record_prediction(**{**base_kwargs, "origin_price": True})  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError):
            tracker.record_prediction(**{**base_kwargs, "predicted_price": True})  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError):
            tracker.record_prediction(**{**base_kwargs, "lower_bound": True})  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError):
            tracker.record_prediction(**{**base_kwargs, "upper_bound": True})  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError):
            tracker.record_prediction(**{**base_kwargs, "confidence_level": True})  # type: ignore[arg-type]

    def test_evaluate_pending_marks_corrupt_string_price_and_bad_date_failed(self, tmp_path: Path) -> None:
        db_path = tmp_path / "tracker_corrupt.db"
        tracker = PredictionTracker(db_path=db_path)
        upsert_stock("AAPL", "XNYS", "Apple Inc.", "USD", "America/New_York", db_path=db_path)
        rec = tracker.record_prediction(
            ticker="AAPL",
            exchange="XNYS",
            forecast_origin_session="2025-01-02",
            origin_price=180.0,
            horizon_sessions=1,
            target_session_date="2025-01-03",
            predicted_price=182.0,
            model_name="linear",
            model_version="v1",
        )
        with closing(get_connection(db_path)) as conn:
            conn.execute(
                "UPDATE predictions SET origin_price = ?, target_session_date = ? WHERE prediction_id = ?",
                ("NOT_A_NUMBER", "BAD_DATE", rec["prediction_id"]),
            )
            conn.commit()

        res = tracker.evaluate_pending_predictions()
        assert res["failed"] == 1
        assert res["evaluated"] == 0


class TestDaemonHardening:
    """Verify non-Real interval rejection in EvaluationDaemon."""

    def test_daemon_rejects_non_real_poll_and_loop_intervals(self, tmp_path: Path) -> None:
        db_path = tmp_path / "daemon_bounds.db"
        with pytest.raises(ValueError, match="poll_interval_seconds"):
            EvaluationDaemon(db_path=db_path, poll_interval_seconds="300")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="poll_interval_seconds"):
            EvaluationDaemon(db_path=db_path, poll_interval_seconds=True)

        daemon = EvaluationDaemon(db_path=db_path, poll_interval_seconds=60)
        with pytest.raises(ValueError, match="interval_seconds"):
            daemon.run_loop(interval_seconds="10", max_iterations=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="interval_seconds"):
            daemon.run_loop(interval_seconds=False, max_iterations=1)
