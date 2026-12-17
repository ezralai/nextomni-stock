"""Track 55 regression tests: Close NULL audit_hash bypass, backup self-overwrite, and corporate action bounds."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.db import (
    backup_database,
    get_connection,
    init_db,
    save_corporate_actions,
    save_prediction,
    save_prediction_evaluation,
    upsert_stock,
    verify_database_integrity,
)
from src.security.validators import SecurityValidationError


def _seed_prediction_and_eval(db_file: Path) -> None:
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan", "USD", "America/New_York", db_path=db_file)
    save_prediction(
        {
            "prediction_id": "p-null-1",
            "ticker": "JPM",
            "exchange": "XNYS",
            "currency": "USD",
            "forecast_origin_timestamp": "2026-04-01T16:00:00",
            "forecast_origin_session": "2026-04-01",
            "origin_price": 200.0,
            "horizon_type": "1_SESSION",
            "horizon_sessions": 1,
            "target_session_date": "2026-04-02",
            "predicted_price": 202.0,
            "model_name": "Linear",
            "model_version": "1.0.0",
        },
        db_path=db_file,
    )
    save_prediction_evaluation(
        {
            "prediction_id": "p-null-1",
            "actual_price": 201.5,
            "actual_source": "YahooFinance",
            "actual_observed_at": "2026-04-02T16:00:00",
            "absolute_error": 0.5,
            "percentage_error": 0.248,
            "actual_direction": 1,
            "predicted_direction": 1,
            "direction_correct": True,
        },
        db_path=db_file,
    )


def test_verify_database_integrity_flags_null_audit_hash_on_predictions_and_evaluations(tmp_path: Path) -> None:
    """Setting audit_hash = NULL on predictions or evaluations must NOT bypass tamper detection."""
    db_file = tmp_path / "null_bypass.db"
    _seed_prediction_and_eval(db_file)

    assert verify_database_integrity(db_file)["is_intact"] is True

    # Tamper prediction by clearing audit_hash to NULL
    conn = get_connection(db_file)
    try:
        with conn:
            conn.execute("UPDATE predictions SET predicted_price = 9999.0, audit_hash = NULL WHERE prediction_id = 'p-null-1';")
    finally:
        conn.close()

    rep_pred = verify_database_integrity(db_file)
    assert rep_pred["is_intact"] is False
    assert "p-null-1" in rep_pred["tampered_predictions"]

    # Also test NULL audit_hash on prediction_evaluations in a fresh DB
    db_eval = tmp_path / "null_bypass_eval.db"
    _seed_prediction_and_eval(db_eval)
    conn = get_connection(db_eval)
    try:
        with conn:
            conn.execute("UPDATE prediction_evaluations SET actual_price = 9999.0, audit_hash = NULL WHERE prediction_id = 'p-null-1';")
    finally:
        conn.close()

    rep_eval = verify_database_integrity(db_eval)
    assert rep_eval["is_intact"] is False
    assert "p-null-1" in rep_eval["tampered_evaluations"]


def test_backup_database_rejects_self_overwrite_and_corporate_actions_reject_non_finite(tmp_path: Path) -> None:
    """backup_database refuses overwriting the active DB; save_corporate_actions rejects NaN/Inf."""
    db_file = tmp_path / "self_backup.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan", "USD", "America/New_York", db_path=db_file)

    with pytest.raises(ValueError, match="cannot overwrite the active source database"):
        backup_database(destination_path=db_file, db_path=db_file)

    bad_actions = pd.DataFrame(
        [{"action_date": "2026-01-10", "action_type": "DIVIDEND", "value": float("nan")}]
    )
    with pytest.raises(SecurityValidationError, match="must be finite"):
        save_corporate_actions("JPM", bad_actions, db_path=db_file)
