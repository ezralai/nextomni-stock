"""Unit tests for cryptographic audit hashing and tamper detection."""

import sqlite3
import pytest
import pandas as pd
from pathlib import Path

from src.data.db import (
    get_connection,
    init_db,
    save_prediction,
    save_prediction_evaluation,
    upsert_stock,
    verify_database_integrity,
)
from src.security.audit import (
    compute_evaluation_audit_hash,
    compute_prediction_audit_hash,
    verify_evaluation_hash,
    verify_prediction_hash,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_audit.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase & Co.", "USD", "America/New_York", db_path=db_file)
    return db_file


def test_audit_hash_determinism():
    """Verify that identical payloads produce identical deterministic SHA-256 digests."""
    pred = {
        "prediction_id": "pred-001",
        "ticker": "JPM",
        "exchange": "XNYS",
        "forecast_origin_session": "2026-10-20",
        "origin_price": 220.50,
        "horizon_type": "5_SESSIONS",
        "horizon_sessions": 5,
        "target_session_date": "2026-10-27",
        "predicted_price": 224.75,
        "model_name": "HistGradientBoosting",
        "model_version": "1.0.0",
    }
    hash1 = compute_prediction_audit_hash(pred)
    hash2 = compute_prediction_audit_hash(pred)
    assert hash1 == hash2
    assert len(hash1) == 64
    assert verify_prediction_hash(pred, hash1) is True

    # Altering field fails verification
    pred_altered = dict(pred)
    pred_altered["predicted_price"] = 225.00
    assert verify_prediction_hash(pred_altered, hash1) is False


def test_database_integrity_verification_and_tamper_detection(temp_db: Path):
    """Verify save_prediction stores hash and detect unauthorized row modifications."""
    # 1. Save valid prediction
    pred = {
        "prediction_id": "pred-test-1",
        "ticker": "JPM",
        "exchange": "XNYS",
        "currency": "USD",
        "forecast_origin_timestamp": "2026-10-20T10:00:00",
        "forecast_origin_session": "2026-10-20",
        "origin_price": 220.0,
        "horizon_type": "1_SESSION",
        "horizon_sessions": 1,
        "target_session_date": "2026-10-21",
        "predicted_price": 221.5,
        "lower_bound": 219.0,
        "upper_bound": 224.0,
        "confidence_level": 0.80,
        "model_name": "HistGradientBoosting",
        "model_version": "1.0.0",
    }
    save_prediction(pred, db_path=temp_db)

    # 2. Check initial integrity
    audit_report = verify_database_integrity(temp_db)
    assert audit_report["is_intact"] is True
    assert audit_report["predictions_audited"] == 1
    assert audit_report["predictions_valid"] == 1
    assert len(audit_report["tampered_predictions"]) == 0

    # 3. Simulate unauthorized database tampering on predicted_price
    conn = get_connection(temp_db)
    with conn:
        conn.execute(
            "UPDATE predictions SET predicted_price = 999.99 WHERE prediction_id = 'pred-test-1';"
        )
    conn.close()

    # 4. Verify tampering is immediately detected
    tamper_report = verify_database_integrity(temp_db)
    assert tamper_report["is_intact"] is False
    assert tamper_report["predictions_valid"] == 0
    assert "pred-test-1" in tamper_report["tampered_predictions"]


def test_evaluation_integrity_and_tamper_detection(temp_db: Path):
    """Verify save_prediction_evaluation stores hash and detects tampering."""
    pred = {
        "prediction_id": "pred-eval-1",
        "ticker": "JPM",
        "exchange": "XNYS",
        "currency": "USD",
        "forecast_origin_timestamp": "2026-10-20T10:00:00",
        "forecast_origin_session": "2026-10-20",
        "origin_price": 220.0,
        "horizon_type": "1_SESSION",
        "horizon_sessions": 1,
        "target_session_date": "2026-10-21",
        "predicted_price": 221.5,
        "model_name": "LinearRidge",
        "model_version": "1.0.0",
    }
    save_prediction(pred, db_path=temp_db)

    eval_rec = {
        "prediction_id": "pred-eval-1",
        "actual_price": 222.0,
        "actual_source": "YahooFinance",
        "actual_observed_at": "2026-10-21T16:00:00",
        "absolute_error": 0.5,
        "percentage_error": 0.225,
        "actual_direction": 1,
        "predicted_direction": 1,
        "direction_correct": True,
    }
    save_prediction_evaluation(eval_rec, db_path=temp_db)

    # 1. Initial report is intact
    report = verify_database_integrity(temp_db)
    assert report["is_intact"] is True
    assert report["evaluations_audited"] == 1
    assert report["evaluations_valid"] == 1

    # 2. Tamper evaluation record
    conn = get_connection(temp_db)
    with conn:
        conn.execute(
            "UPDATE prediction_evaluations SET actual_price = 300.0 WHERE prediction_id = 'pred-eval-1';"
        )
    conn.close()

    tamper_report = verify_database_integrity(temp_db)
    assert tamper_report["is_intact"] is False
    assert "pred-eval-1" in tamper_report["tampered_evaluations"]


def test_hmac_requires_configured_secret_no_hardcoded_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sign_model_artifact and verify_model_artifact fail closed when HMAC secret is unset."""
    from src.security.audit import sign_model_artifact, verify_model_artifact
    from src.security.validators import SecurityValidationError

    artifact = tmp_path / "dummy.joblib"
    artifact.write_bytes(b"serialized-payload")

    monkeypatch.delenv("NEXTOMNI_STOCK_HMAC_SECRET", raising=False)

    with pytest.raises(SecurityValidationError, match="NEXTOMNI_STOCK_HMAC_SECRET"):
        sign_model_artifact(artifact)

    with pytest.raises(SecurityValidationError, match="NEXTOMNI_STOCK_HMAC_SECRET"):
        verify_model_artifact(artifact)

    # Explicit key still works without env var
    sig_path = sign_model_artifact(artifact, secret_key="explicit-test-secret")
    assert sig_path.is_file()
    assert verify_model_artifact(artifact, secret_key="explicit-test-secret") is True
    assert verify_model_artifact(artifact, secret_key="wrong-secret") is False


def test_all_model_loaders_fail_closed_when_sig_missing(tmp_path: Path) -> None:
    """Verify deleting .sig sidecar causes SecurityValidationError across all 6 model loaders."""
    import numpy as np
    from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
    from src.models.ensemble import ConvexEnsembleForecaster
    from src.models.gb_model import GradientBoostingForecaster
    from src.models.linear_model import LinearRegressionForecaster
    from src.models.multi_horizon import MultiHorizonForecaster
    from src.models.stacking import StackingForecaster
    from src.security.validators import SecurityValidationError

    rng = np.random.default_rng(7)
    n = 70
    X = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(0, 1, n),
        "vol_regime_ratio": rng.uniform(0.8, 1.3, n),
        "rolling_vol_21": rng.uniform(0.01, 0.03, n),
    })
    p = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))))
    y = p * (1.0 + rng.normal(0.001, 0.01, n))

    # 1-5: Individual forecasters
    models = [
        ("lin.joblib", LinearRegressionForecaster().fit(X, y, p), LinearRegressionForecaster),
        ("gb.joblib", GradientBoostingForecaster(max_iter=10, min_samples_leaf=5).fit(X, y, p, fit_quantiles=False), GradientBoostingForecaster),
        ("ens.joblib", ConvexEnsembleForecaster().fit(X, y, p, fit_quantiles=False), ConvexEnsembleForecaster),
        ("adap.joblib", RegimeAdaptiveForecaster().fit(X, y, p, fit_quantiles=False), RegimeAdaptiveForecaster),
        ("stack.joblib", StackingForecaster(n_splits=2, min_fold_size=20).fit(X, y, p, fit_quantiles=False), StackingForecaster),
    ]
    for fname, model, cls in models:
        mpath = tmp_path / fname
        model.save(mpath)
        sig_path = mpath.with_name(f"{mpath.name}.sig")
        assert sig_path.exists()
        sig_path.unlink()

        with pytest.raises(SecurityValidationError):
            cls.load(mpath)

    # 6: MultiHorizonForecaster metadata.joblib.sig deleted
    dates = pd.date_range("2024-01-01", periods=80, freq="B").strftime("%Y-%m-%d")
    prices = [100.0]
    for r in rng.normal(0.0005, 0.01, 79):
        prices.append(prices[-1] * (1.0 + r))
    df = pd.DataFrame({
        "ticker": ["TEST"] * 80,
        "exchange": ["XNYS"] * 80,
        "session_date": dates,
        "open": prices,
        "high": [px * 1.01 for px in prices],
        "low": [px * 0.99 for px in prices],
        "close": prices,
        "adj_close": prices,
        "volume": [100_000] * 80,
        "data_status": ["END_OF_DAY"] * 80,
        "provider": ["Mock"] * 80,
    })
    mh = MultiHorizonForecaster(model_family="linear").fit(df)
    save_dir = mh.save_models(tmp_path, ticker="TEST")
    meta_sig = save_dir / "metadata.joblib.sig"
    assert meta_sig.exists()
    meta_sig.unlink()

    with pytest.raises(SecurityValidationError):
        MultiHorizonForecaster.load_models(tmp_path, ticker="TEST")


def test_system_health_reports_missing_hmac_secret_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_system_health_audit fails cleanly if models exist without NEXTOMNI_STOCK_HMAC_SECRET."""
    from src.security.health import run_system_health_audit

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "orphan.joblib").write_bytes(b"fake-model")

    monkeypatch.delenv("NEXTOMNI_STOCK_HMAC_SECRET", raising=False)
    receipt = run_system_health_audit(db_path=tmp_path / "health.db", models_dir=models_dir)
    assert receipt.is_healthy is False
    assert receipt.model_signatures == "FAIL"
    assert "NEXTOMNI_STOCK_HMAC_SECRET" in receipt.summary
