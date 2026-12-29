"""Track 77 regression tests for Kalman Filter causality/resilience and BOCPD hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.changepoints import compute_bocpd_series, detect_bayesian_changepoints
from src.analytics.kalman import (
    OnlineKalmanFilterPairsTracker,
    estimate_kalman_spread_series,
    evaluate_kalman_pairs_profile,
)


def test_kalman_spread_std_is_strictly_causal_and_update_survives_nan():
    # Prefix must be identical regardless of extreme future shock at index 10+
    x_base = np.linspace(100.0, 120.0, 25)
    y_base = 2.0 * x_base + 5.0
    y_shock = y_base.copy()
    y_shock[10:] += 500.0

    df_base = estimate_kalman_spread_series(y_base, x_base)
    df_shock = estimate_kalman_spread_series(y_shock, x_base)
    np.testing.assert_allclose(
        df_base["spread_std"].iloc[:10].to_numpy(),
        df_shock["spread_std"].iloc[:10].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )

    tracker = OnlineKalmanFilterPairsTracker()
    a1, b1, _, _ = tracker.update(205.0, 100.0)
    a2, b2, e2, z2 = tracker.update(float("nan"), 101.0)
    assert (a2, b2, e2, z2) == (a1, b1, 0.0, 0.0)
    a3, b3, e3, z3 = tracker.update(207.0, 101.0)
    assert all(math.isfinite(v) for v in (a3, b3, e3, z3))


def test_kalman_profile_filters_inf_and_uses_unbiased_ols_beta(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track77-test-secret-key-0123456789")
    dates = pd.date_range("2025-01-02", periods=30, freq="B").strftime("%Y-%m-%d")
    x = np.linspace(50.0, 80.0, 30)
    y = 3.0 * x + 10.0  # Exact linear slope beta = 3.0

    df_x = pd.DataFrame({"session_date": dates, "adj_close": x})
    df_y = pd.DataFrame({"session_date": dates, "adj_close": y})
    df_y.loc[5, "adj_close"] = np.inf

    rec = evaluate_kalman_pairs_profile("Y", "X", df_y, df_x)
    assert rec.ols_static_beta == pytest.approx(3.0, abs=1e-9)
    assert math.isfinite(rec.latest_beta)
    assert rec.verify_integrity() is True


def test_bocpd_handles_single_column_without_session_date_and_validates_params():
    for bad_lam in (True, 0, -10, 5.5):
        with pytest.raises(ValueError, match="hazard_lambda"):
            compute_bocpd_series([0.01] * 20, hazard_lambda=bad_lam)  # type: ignore[arg-type]

    for bad_mrl in (True, 0, 1, -5, 10.5):
        with pytest.raises(ValueError, match="max_run_length"):
            compute_bocpd_series([0.01] * 20, max_run_length=bad_mrl)  # type: ignore[arg-type]

    # Single-column DataFrame with no session_date column and an inf price
    prices = [100.0 + i * 0.5 for i in range(25)]
    prices[8] = float("inf")
    df_one_col = pd.DataFrame({"adj_close": prices})
    receipt = detect_bayesian_changepoints(df_one_col, ticker="TEST", hazard_lambda=50)
    assert receipt.sample_sessions >= 20
    assert math.isfinite(receipt.current_change_point_prob)
