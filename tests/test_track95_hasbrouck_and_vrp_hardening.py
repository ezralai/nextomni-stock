"""Track 95: Hasbrouck VAR & Variance Risk Premium Hardening Tests."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.analytics.hasbrouck_var import (
    classify_market_quality_regime,
    construct_signed_order_flow,
    estimate_hasbrouck_var,
    evaluate_hasbrouck_var_profile,
)
from src.analytics.variance_risk_premium import (
    classify_vrp_regime,
    compute_newey_west_ols,
    evaluate_variance_risk_premium_profile,
)


def test_hasbrouck_regime_and_parameter_validation() -> None:
    """Reject NaN/bool/float parameters in Hasbrouck VAR functions."""
    with pytest.raises(ValueError, match="information_share_pct"):
        classify_market_quality_regime(float("nan"))
    with pytest.raises(ValueError, match="information_share_pct"):
        classify_market_quality_regime(True)  # type: ignore[arg-type]

    rng = np.random.default_rng(42)
    r = rng.normal(0.0, 0.01, 50)
    x = rng.normal(0.0, 1.0, 50)
    with pytest.raises(ValueError, match="lags"):
        estimate_hasbrouck_var(r, x, lags=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lags"):
        estimate_hasbrouck_var(r, x, lags=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="irf_horizon"):
        estimate_hasbrouck_var(r, x, irf_horizon=0)


def test_hasbrouck_pairwise_sanitization_and_db_sorting() -> None:
    """Filter NaN/inf/non-positive prices and negative volumes pairwise without shifting."""
    rng = np.random.default_rng(7)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    prices = pd.Series(100.0 + np.cumsum(rng.normal(0.05, 0.8, n)), index=dates)
    volumes = pd.Series(rng.uniform(1e5, 5e5, n), index=dates)

    # Inject corrupt price at idx 5 and corrupt volume at idx 10
    p_bad = prices.copy()
    v_bad = volumes.copy()
    p_bad.iloc[5] = np.nan
    p_bad.iloc[12] = -5.0
    v_bad.iloc[10] = -100.0
    v_bad.iloc[15] = np.inf

    rets, flows = construct_signed_order_flow(p_bad.iloc[::-1], v_bad.iloc[::-1])
    assert len(rets) == n - 4 - 1
    assert np.all(np.isfinite(rets))
    assert np.all(np.isfinite(flows))

    # Non-finite returns/flows passed directly to VAR estimator must be filtered cleanly
    rets_corrupt = rets.copy()
    rets_corrupt[3] = np.nan
    flows_corrupt = flows.copy()
    flows_corrupt[6] = np.inf
    res = estimate_hasbrouck_var(rets_corrupt, flows_corrupt, lags=2, irf_horizon=10)
    assert np.isfinite(res[0]) and np.isfinite(res[1]) and 0.0 <= res[4] <= 100.0

    # Unsorted DB observations must sort chronologically by session_date
    df_obs = pd.DataFrame({
        "session_date": [f"2025-01-{i + 1:02d}" for i in range(50)],
        "adj_close": prices.iloc[:50].values,
        "volume": volumes.iloc[:50].values,
    })
    with patch("src.data.db.get_observations", return_value=df_obs):
        r_sorted = evaluate_hasbrouck_var_profile("AAPL", var_lags=2, irf_horizon=10, lookback_window=50)
    with patch("src.data.db.get_observations", return_value=df_obs.iloc[::-1]):
        r_unsorted = evaluate_hasbrouck_var_profile("AAPL", var_lags=2, irf_horizon=10, lookback_window=50)
    assert r_sorted.permanent_impact_bps == pytest.approx(r_unsorted.permanent_impact_bps, rel=1e-9)
    assert r_unsorted.verify_integrity() is True


def test_vrp_regime_ols_and_parameter_validation() -> None:
    """Reject NaN/bool/negative/non-integer parameters in VRP functions."""
    with pytest.raises(ValueError, match="variance_risk_premium"):
        classify_vrp_regime(float("nan"), 1.0)
    with pytest.raises(ValueError, match="vol_spread"):
        classify_vrp_regime(1.0, True)  # type: ignore[arg-type]

    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    y = np.array([0.01, 0.02, 0.03, np.inf, 0.05, 0.06])
    alpha, beta, t_stat, p_val, r2_pct = compute_newey_west_ols(x, y, lags=1)
    assert all(np.isfinite(v) for v in (alpha, beta, t_stat, p_val, r2_pct))

    with pytest.raises(ValueError, match="lags"):
        compute_newey_west_ols(np.arange(5, dtype=float), np.arange(5, dtype=float), lags=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_newey_west_ols(np.arange(5, dtype=float), np.arange(4, dtype=float), lags=1)


def test_vrp_profile_sanitization_bounds_and_db_sorting() -> None:
    """Sanitize non-positive/inf prices, sort unsorted DB rows, and validate VRP params."""
    rng = np.random.default_rng(19)
    n = 90
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n))), index=dates)

    p_corrupt = prices.copy()
    p_corrupt.iloc[4] = 0.0
    p_corrupt.iloc[9] = np.inf
    p_corrupt.iloc[14] = -3.0

    receipt = evaluate_variance_risk_premium_profile(
        ticker="SPY",
        asset_prices=p_corrupt.iloc[::-1],
        implied_volatility=0.25,
        horizon_sessions=15,
        lookback_window=70,
    )
    assert receipt.verify_integrity() is True
    assert np.isfinite(receipt.variance_risk_premium)

    with pytest.raises(ValueError, match="implied_volatility must be non-negative"):
        evaluate_variance_risk_premium_profile("SPY", asset_prices=prices, implied_volatility=-0.1)
    with pytest.raises(ValueError, match="horizon_sessions"):
        evaluate_variance_risk_premium_profile("SPY", asset_prices=prices, horizon_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_variance_risk_premium_profile("SPY", asset_prices=prices, horizon_sessions=21, lookback_window=10)

    # Unsorted DB observations must produce identical result to chronologically sorted rows
    df_obs = pd.DataFrame({
        "session_date": [d.strftime("%Y-%m-%d") for d in dates],
        "adj_close": prices.values,
    })
    with patch("src.data.db.get_observations", return_value=df_obs):
        r_sorted = evaluate_variance_risk_premium_profile("SPY", implied_volatility=0.25, horizon_sessions=15, lookback_window=70)
    with patch("src.data.db.get_observations", return_value=df_obs.iloc[::-1]):
        r_unsorted = evaluate_variance_risk_premium_profile("SPY", implied_volatility=0.25, horizon_sessions=15, lookback_window=70)
    assert r_sorted.realized_volatility_pct == pytest.approx(r_unsorted.realized_volatility_pct, rel=1e-9)
    assert r_unsorted.verify_integrity() is True
