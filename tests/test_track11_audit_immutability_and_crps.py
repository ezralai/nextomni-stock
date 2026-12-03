"""Regression tests for Track 11: Append-Only Prediction Audit Immutability
and SQLite Schema Alignment in evaluate_probabilistic_forecasts().
"""

from pathlib import Path
import pytest

from src.data.db import (
    get_predictions,
    init_db,
    save_prediction,
    save_prediction_evaluation,
    update_prediction_status,
    upsert_stock,
    verify_database_integrity,
)
from src.evaluation.probabilistic import evaluate_probabilistic_forecasts
from src.security.validators import SecurityValidationError


def _seed_evaluated_predictions(db_file: Path, count: int = 5) -> list[str]:
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_file)
    pred_ids = []
    for i in range(count):
        pid = f"pred-imm-{i}"
        pred_ids.append(pid)
        save_prediction(
            {
                "prediction_id": pid,
                "ticker": "JPM",
                "exchange": "XNYS",
                "currency": "USD",
                "forecast_origin_timestamp": f"2025-01-0{i+1}T16:00:00",
                "forecast_origin_session": f"2025-01-0{i+1}",
                "origin_price": 200.0 + i,
                "horizon_type": "1_SESSION",
                "horizon_sessions": 1,
                "target_session_date": f"2025-01-0{i+2}",
                "predicted_price": 202.0 + i,
                "lower_bound": 198.0 + i,
                "upper_bound": 206.0 + i,
                "confidence_level": 0.80,
                "model_name": "StackingMetaLearner",
                "model_version": "1.0.0",
            },
            db_path=db_file,
        )
        inserted = save_prediction_evaluation(
            {
                "prediction_id": pid,
                "actual_price": 201.5 + i,
                "actual_source": "SQLite_Cache",
                "actual_observed_at": f"2025-01-0{i+2}T16:05:00",
                "absolute_error": 0.5,
                "percentage_error": 0.25,
                "actual_direction": 1,
                "predicted_direction": 1,
                "direction_correct": True,
            },
            db_path=db_file,
        )
        assert inserted == 1
    return pred_ids


def test_prediction_evaluation_is_append_only_and_immutable(tmp_path: Path) -> None:
    """Verify duplicate save_prediction_evaluation calls never overwrite existing records."""
    db_file = tmp_path / "audit_immutability.db"
    pred_ids = _seed_evaluated_predictions(db_file, count=1)
    pid = pred_ids[0]

    # Attempt to overwrite with different actual_price
    dup_inserted = save_prediction_evaluation(
        {
            "prediction_id": pid,
            "actual_price": 999.99,
            "actual_source": "MaliciousOverwrite",
            "actual_observed_at": "2025-01-03T16:05:00",
            "absolute_error": 797.99,
            "percentage_error": 79.8,
            "actual_direction": 1,
            "predicted_direction": 1,
            "direction_correct": True,
        },
        db_path=db_file,
    )
    assert dup_inserted == 0

    df = get_predictions(db_path=db_file)
    assert float(df.iloc[0]["actual_price"]) == 201.5
    assert df.iloc[0]["status"] == "EVALUATED"
    assert verify_database_integrity(db_file)["is_intact"] is True

    # Attempt to downgrade EVALUATED prediction back to PENDING is blocked
    update_prediction_status(pid, "PENDING", db_path=db_file)
    df_after = get_predictions(db_path=db_file)
    assert df_after.iloc[0]["status"] == "EVALUATED"

    # Invalid status raises SecurityValidationError
    with pytest.raises(SecurityValidationError):
        update_prediction_status(pid, "DROP_TABLE", db_path=db_file)


def test_evaluate_probabilistic_forecasts_accepts_canonical_sqlite_schema(tmp_path: Path) -> None:
    """Verify evaluate_probabilistic_forecasts works directly on get_predictions() DataFrames."""
    db_file = tmp_path / "prob_sqlite.db"
    _seed_evaluated_predictions(db_file, count=5)

    preds_df = get_predictions(status="EVALUATED", db_path=db_file)
    receipt = evaluate_probabilistic_forecasts(preds_df, horizon_sessions=1)

    assert receipt.sample_size == 5
    assert receipt.ticker == "JPM"
    assert receipt.mean_crps > 0.0
    assert receipt.mean_mae == pytest.approx(0.5, abs=1e-4)
    assert receipt.empirical_coverage_80_pct == 100.0
    assert receipt.mean_winkler_score_80 > 0.0
