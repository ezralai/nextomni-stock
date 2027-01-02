"""Track 129: Hardening src/data/db.py persistence, pruning, and audit bounds."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.db import (
    init_db,
    prune_raw_payloads,
    save_corporate_actions,
    save_prediction,
    save_prediction_evaluation,
    upsert_stock,
)
from src.security.validators import SecurityValidationError


class TestDbHardening:
    """Verify non-bool Integral pruning, corporate-action schema, and DB defense-in-depth."""

    def test_prune_raw_payloads_rejects_bool_and_float(self, tmp_path: Path) -> None:
        db_path = tmp_path / "prune.db"
        init_db(db_path)
        with pytest.raises(ValueError, match="retention_days"):
            prune_raw_payloads(retention_days=True, db_path=db_path)
        with pytest.raises(ValueError, match="retention_days"):
            prune_raw_payloads(retention_days=1.5, db_path=db_path)  # type: ignore[arg-type]

    def test_save_corporate_actions_validates_required_columns(self, tmp_path: Path) -> None:
        db_path = tmp_path / "actions.db"
        init_db(db_path)
        bad_df = pd.DataFrame({"action_type": ["DIVIDEND"], "action_date": ["2025-01-02"]})
        with pytest.raises(ValueError, match="corporate_actions"):
            save_corporate_actions("AAPL", bad_df, db_path=db_path)

    def test_save_prediction_and_evaluation_enforce_defense_in_depth_bounds(self, tmp_path: Path) -> None:
        db_path = tmp_path / "pred_bounds.db"
        init_db(db_path)
        upsert_stock("AAPL", "XNYS", "Apple Inc.", "USD", "America/New_York", db_path=db_path)

        base_pred = {
            "prediction_id": "p-129",
            "ticker": "AAPL",
            "exchange": "XNYS",
            "currency": "USD",
            "forecast_origin_timestamp": "2025-01-02T16:00:00",
            "forecast_origin_session": "2025-01-02",
            "origin_price": 180.0,
            "horizon_type": "1_SESSION",
            "horizon_sessions": 1,
            "target_session_date": "2025-01-03",
            "predicted_price": 182.0,
            "model_name": "linear",
            "model_version": "v1",
        }
        with pytest.raises(SecurityValidationError, match="strictly positive"):
            save_prediction({**base_pred, "origin_price": 0.0}, db_path=db_path)
        with pytest.raises(SecurityValidationError, match="horizon_sessions"):
            save_prediction({**base_pred, "horizon_sessions": True}, db_path=db_path)
        with pytest.raises(SecurityValidationError, match="lower_bound"):
            save_prediction({**base_pred, "lower_bound": 190.0, "upper_bound": 170.0}, db_path=db_path)

        save_prediction(base_pred, db_path=db_path)

        base_eval = {
            "prediction_id": "p-129",
            "actual_price": 181.0,
            "actual_source": "YahooFinance",
            "actual_observed_at": "2025-01-03T16:00:00",
            "absolute_error": 1.0,
            "percentage_error": 0.55,
            "actual_direction": 1,
            "predicted_direction": 1,
            "direction_correct": True,
        }
        with pytest.raises(SecurityValidationError, match="actual_price"):
            save_prediction_evaluation({**base_eval, "actual_price": -1.0}, db_path=db_path)
        with pytest.raises(SecurityValidationError, match="non-negative"):
            save_prediction_evaluation({**base_eval, "absolute_error": -0.1}, db_path=db_path)
        with pytest.raises(SecurityValidationError, match="actual_direction"):
            save_prediction_evaluation({**base_eval, "actual_direction": True}, db_path=db_path)
        with pytest.raises(SecurityValidationError, match="predicted_direction"):
            save_prediction_evaluation({**base_eval, "predicted_direction": 2}, db_path=db_path)

        assert save_prediction_evaluation(base_eval, db_path=db_path) == 1
