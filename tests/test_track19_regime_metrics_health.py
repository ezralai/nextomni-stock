"""Track 19 regression tests for market regime, evaluation metrics, and system health audit."""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.analytics.regime import detect_market_regime
from src.data.db import get_connection, init_db, save_prediction, save_prediction_evaluation, upsert_stock
from src.evaluation.metrics import (
    calculate_all_metrics,
    calculate_diebold_mariano_test,
    calculate_directional_significance,
    calculate_mae,
)
from src.security.health import run_system_health_audit


def test_detect_market_regime_sanitizes_zero_nan_and_missing_columns():
    with pytest.raises(ValueError, match="adj_close"):
        detect_market_regime(pd.DataFrame({"close": [100.0] * 30}))

    # 25 valid positive prices mixed with NaN/zero/negative values, no session_date column
    prices = [100.0 + i * 0.5 for i in range(25)] + [0.0, -5.0, np.nan]
    df = pd.DataFrame({"adj_close": prices})
    receipt = detect_market_regime(df)
    assert math.isfinite(receipt.sentiment_score)
    assert math.isfinite(receipt.rolling_vol_annualized)
    assert receipt.current_price > 0.0

    # Fewer than 20 finite positive prices after sanitization must raise ValueError
    mostly_bad = pd.DataFrame({"adj_close": [100.0] * 10 + [0.0, np.nan] * 10})
    with pytest.raises(ValueError, match="Insufficient observations"):
        detect_market_regime(mostly_bad)


def test_evaluation_metrics_filter_non_finite_and_reject_mismatched_lengths():
    origin = np.array([100.0, 102.0, 104.0, 106.0, 108.0, 110.0])
    target = np.array([102.0, 105.0, np.nan, 109.0, 112.0, 115.0])
    pred = np.array([101.5, 104.5, 106.0, 108.5, 111.5, 114.5])
    base = np.array([100.0, 102.0, 104.0, 106.0, 108.0, 110.0])

    metrics = calculate_all_metrics(origin, target, pred)
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["mae"] == pytest.approx(0.5, abs=1e-4)

    dm = calculate_diebold_mariano_test(target, pred, base, horizon=1)
    assert dm["n_samples"] == 5
    assert math.isfinite(dm["dm_stat"])

    sig = calculate_directional_significance(origin, target, pred)
    assert sig["n_samples"] == 5
    assert sig["correct_count"] == 5

    with pytest.raises(ValueError, match="identical length"):
        calculate_mae(np.array([1.0, 2.0]), np.array([1.0]))


def test_system_health_audit_counts_tampered_evaluations(tmp_path: Path):
    db_path = tmp_path / "health_eval_tamper.db"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    init_db(db_path)

    upsert_stock("AAPL", "XNAS", "Apple Inc.", "USD", "America/New_York", db_path=db_path)
    pred_id = "pred-track19-eval-1"
    save_prediction(
        {
            "prediction_id": pred_id,
            "ticker": "AAPL",
            "exchange": "XNAS",
            "currency": "USD",
            "forecast_origin_timestamp": "2026-01-05T16:00:00",
            "forecast_origin_session": "2026-01-05",
            "origin_price": 180.0,
            "horizon_type": "1_SESSION",
            "horizon_sessions": 1,
            "target_session_date": "2026-01-06",
            "predicted_price": 182.0,
            "model_name": "LinearRidge",
            "model_version": "1.0.0",
        },
        db_path=db_path,
    )
    save_prediction_evaluation(
        {
            "prediction_id": pred_id,
            "actual_price": 183.0,
            "actual_source": "YahooFinance",
            "actual_observed_at": "2026-01-06T16:00:00",
            "absolute_error": 1.0,
            "percentage_error": 0.55,
            "actual_direction": 1,
            "predicted_direction": 1,
            "direction_correct": True,
        },
        db_path=db_path,
    )

    # Tamper directly with the evaluation record in SQLite
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE prediction_evaluations SET actual_price = 999.0 WHERE prediction_id = ?", (pred_id,))
        conn.commit()
    finally:
        conn.close()

    receipt = run_system_health_audit(db_path=db_path, models_dir=models_dir)
    assert receipt.is_healthy is False
    assert receipt.prediction_audit == "FAIL"
    assert receipt.tampered_predictions_count == 1
    assert "1 evaluations" in receipt.summary
