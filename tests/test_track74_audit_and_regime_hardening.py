"""Track 74 regression tests for audit canonicalization and flat-series regime detection."""

import numpy as np
import pandas as pd

from src.analytics.regime import detect_market_regime
from src.security.audit import (
    compute_evaluation_audit_hash,
    compute_prediction_audit_hash,
    verify_audit_manifest,
    verify_evaluation_hash,
    verify_prediction_hash,
)


def test_audit_canonicalization_normalizes_negative_zero_and_numpy_scalars():
    rec_py = {
        "prediction_id": "p-1",
        "ticker": "AAPL",
        "exchange": "XNYS",
        "forecast_origin_session": "2025-01-02",
        "origin_price": 0.0,
        "horizon_type": "1_SESSION",
        "horizon_sessions": 1,
        "target_session_date": "2025-01-03",
        "predicted_price": 150.25,
        "model_name": "linear",
        "model_version": "1.0",
    }
    rec_np = dict(
        rec_py,
        origin_price=-0.0,
        horizon_sessions=np.int64(1),
        predicted_price=np.float64(150.25),
    )
    assert compute_prediction_audit_hash(rec_py) == compute_prediction_audit_hash(rec_np)

    eval_py = {
        "prediction_id": "p-1",
        "actual_price": 150.0,
        "actual_source": "YahooFinance",
        "absolute_error": 0.0,
        "percentage_error": -0.0,
        "direction_correct": True,
    }
    eval_alt = dict(eval_py, percentage_error=0.0, actual_price=np.float64(150.0))
    assert compute_evaluation_audit_hash(eval_py) == compute_evaluation_audit_hash(eval_alt)


def test_audit_verify_functions_fail_closed_on_non_string_expected_hash():
    rec = {"prediction_id": "p-1", "predicted_price": 100.0}
    for bad_hash in (None, "", "   ", float("nan"), 12345):
        assert verify_prediction_hash(rec, bad_hash) is False  # type: ignore[arg-type]
        assert verify_evaluation_hash(rec, bad_hash) is False  # type: ignore[arg-type]
        assert verify_audit_manifest([rec], bad_hash) is False  # type: ignore[arg-type]


def test_detect_market_regime_classifies_flat_price_series_as_low_vol_bull_trend():
    df = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-02", periods=30, freq="B").strftime("%Y-%m-%d"),
            "adj_close": [100.0] * 30,
        }
    )
    receipt = detect_market_regime(df)
    assert receipt.rolling_vol_annualized == 0.0
    assert receipt.vol_percentile_1y == 0.0
    assert receipt.volatility_regime == "LOW_VOL"
    assert receipt.regime == "BULL_TREND"
