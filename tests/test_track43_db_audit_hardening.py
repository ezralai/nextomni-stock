"""Track 43 regression tests for authoritative DB audit hashing and status/confidence allowlists."""

from pathlib import Path
import pytest

from src.data.db import (
    get_predictions,
    init_db,
    save_prediction,
    save_prediction_evaluation,
    upsert_stock,
    verify_database_integrity,
)
from src.security.validators import SecurityValidationError


def _valid_pred(pred_id: str = "pred-t43-1") -> dict:
    return {
        "prediction_id": pred_id,
        "ticker": "JPM",
        "exchange": "XNYS",
        "currency": "USD",
        "forecast_origin_timestamp": "2025-01-06T16:00:00",
        "forecast_origin_session": "2025-01-06",
        "origin_price": 220.0,
        "horizon_type": "1_SESSION",
        "horizon_sessions": 1,
        "target_session_date": "2025-01-07",
        "predicted_price": 222.0,
        "confidence_level": 0.80,
        "model_name": "LinearRidge",
        "model_version": "1.0.0",
    }


def test_db_computes_authoritative_audit_hashes_ignoring_forged_input(tmp_path: Path):
    db_path = tmp_path / "t43_auth_hash.db"
    init_db(db_path)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_path)

    pred = _valid_pred("pred-forged-1")
    pred["audit_hash"] = "0" * 64  # forged hash must be ignored
    save_prediction(pred, db_path=db_path)

    eval_rec = {
        "prediction_id": "pred-forged-1",
        "actual_price": 223.0,
        "actual_source": "YahooFinance",
        "actual_observed_at": "2025-01-07T16:00:00",
        "absolute_error": 1.0,
        "percentage_error": 0.45,
        "actual_direction": 1,
        "predicted_direction": 1,
        "direction_correct": True,
        "audit_hash": "f" * 64,  # forged hash must be ignored
    }
    save_prediction_evaluation(eval_rec, db_path=db_path)

    integrity = verify_database_integrity(db_path=db_path)
    assert integrity["is_intact"] is True
    assert integrity["predictions_valid"] == 1
    assert integrity["evaluations_valid"] == 1


def test_db_validates_prediction_status_and_confidence_allowlists(tmp_path: Path):
    db_path = tmp_path / "t43_allowlist.db"
    init_db(db_path)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_path)

    bad_status = _valid_pred("pred-bad-status")
    bad_status["status"] = "BOGUS_STATE"
    with pytest.raises(SecurityValidationError, match="Invalid prediction status"):
        save_prediction(bad_status, db_path=db_path)

    bad_conf = _valid_pred("pred-bad-conf")
    bad_conf["confidence_level"] = float("nan")
    with pytest.raises(SecurityValidationError, match="confidence_level"):
        save_prediction(bad_conf, db_path=db_path)

    with pytest.raises(SecurityValidationError, match="Invalid prediction status"):
        get_predictions(status="BOGUS_STATE", db_path=db_path)
