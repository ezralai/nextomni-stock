"""Track 96: Idiosyncratic Volatility & Pastor-Stambaugh Liquidity Hardening Tests."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.analytics.idiosyncratic_volatility import (
    classify_ivol_regime_and_haircut,
    compute_idiosyncratic_higher_moments,
    evaluate_idiosyncratic_volatility_profile,
    extract_factor_residuals,
)
from src.analytics.pastor_stambaugh import (
    classify_pastor_stambaugh_regime,
    compute_liquidity_beta,
    compute_stock_liquidity_gamma,
    evaluate_pastor_stambaugh_profile,
    extract_liquidity_innovations,
)


def test_ivol_moments_and_regime_validation() -> None:
    """Reject non-finite/bool/negative IVOL parameters and filter NaN residuals."""
    with pytest.raises(ValueError, match="ivol_ann_pct"):
        classify_ivol_regime_and_haircut(float("nan"))
    with pytest.raises(ValueError, match="ivol_ann_pct"):
        classify_ivol_regime_and_haircut(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        classify_ivol_regime_and_haircut(-5.0)

    resids = np.array([-0.02, np.nan, -0.01, np.inf, 0.01, 0.02])
    out = compute_idiosyncratic_higher_moments(resids, degrees_of_freedom=3)
    assert all(np.isfinite(v) for v in out)

    with pytest.raises(ValueError, match="degrees_of_freedom"):
        compute_idiosyncratic_higher_moments(resids, degrees_of_freedom=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one finite"):
        compute_idiosyncratic_higher_moments(np.array([np.nan, np.inf]), degrees_of_freedom=1)


def test_ivol_residuals_and_profile_sanitization_and_db_sorting() -> None:
    """Pairwise-filter non-finite returns, sanitize prices, and sort unsorted DB benchmarks."""
    rng = np.random.default_rng(42)
    rm = rng.normal(0.0005, 0.01, 40)
    ri = 1.1 * rm + rng.normal(0.0, 0.005, 40)
    ri[4] = np.nan
    rm[9] = -np.inf

    resids, alpha, tot_vol, r2, dof = extract_factor_residuals(ri, rm, risk_free_rate_ann=0.04)
    assert len(resids) == 38
    assert all(np.isfinite(v) for v in (alpha, tot_vol, r2))

    bad_factors = pd.DataFrame({"SMB": np.zeros(40), "HML": np.zeros(40)})
    with pytest.raises(ValueError, match="missing required columns"):
        extract_factor_residuals(ri, rm, factor_df=bad_factors)

    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    p_a = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n))), index=dates)
    p_b = pd.Series(400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.010, n))), index=dates)
    p_a_corrupt = p_a.copy()
    p_a_corrupt.iloc[3] = 0.0
    p_a_corrupt.iloc[7] = np.inf

    receipt = evaluate_idiosyncratic_volatility_profile(
        ticker="AAPL",
        asset_prices=p_a_corrupt.iloc[::-1],
        benchmark_prices=p_b.iloc[::-1],
        lookback_window=40,
    )
    assert receipt.verify_integrity() is True
    assert np.isfinite(receipt.idiosyncratic_vol_ann_pct)

    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_idiosyncratic_volatility_profile("AAPL", p_a, benchmark_prices=p_b, lookback_window=True)  # type: ignore[arg-type]

    # Unsorted DB benchmark rows must match chronologically sorted rows
    df_bench = pd.DataFrame({
        "session_date": [d.strftime("%Y-%m-%d") for d in dates],
        "adj_close": p_b.values,
    })
    with patch("src.data.db.get_observations", return_value=df_bench):
        r_sorted = evaluate_idiosyncratic_volatility_profile("AAPL", p_a.values, lookback_window=40)
    with patch("src.data.db.get_observations", return_value=df_bench.iloc[::-1]):
        r_unsorted = evaluate_idiosyncratic_volatility_profile("AAPL", p_a.values, lookback_window=40)
    assert r_sorted.idiosyncratic_vol_ann_pct == pytest.approx(r_unsorted.idiosyncratic_vol_ann_pct, rel=1e-9)


def test_pastor_stambaugh_helpers_validation() -> None:
    """Validate regime, gamma, AR(2) innovations, and liquidity beta helpers against bad inputs."""
    with pytest.raises(ValueError, match="liquidity_beta"):
        classify_pastor_stambaugh_regime(float("nan"))
    with pytest.raises(ValueError, match="liquidity_beta"):
        classify_pastor_stambaugh_regime(False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="identical lengths"):
        compute_stock_liquidity_gamma(np.zeros(12), np.zeros(11), np.ones(12), np.ones(12))

    with pytest.raises(ValueError, match="at least one finite"):
        extract_liquidity_innovations(np.array([np.nan, -np.inf]))

    rng = np.random.default_rng(13)
    ra = rng.normal(0.0, 0.01, 25)
    rm = rng.normal(0.0, 0.01, 25)
    u = rng.normal(0.0, 1.0, 25)
    ra[2] = np.nan
    u[5] = np.inf
    out = compute_liquidity_beta(ra, rm, u, risk_free_rate_ann=0.04)
    assert all(np.isfinite(v) for v in (out[0], out[1], out[2], out[3], out[5], out[6]))

    with pytest.raises(ValueError, match="identical lengths"):
        compute_liquidity_beta(ra, rm[:-1], u)


def test_pastor_stambaugh_profile_pairwise_sanitization_and_db_sorting() -> None:
    """Filter non-positive prices and negative volumes pairwise and sort unsorted DB benchmarks."""
    rng = np.random.default_rng(21)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    p_a = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n))), index=dates)
    v_a = pd.Series(rng.uniform(5e5, 2e6, n), index=dates)
    p_m = pd.Series(400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n))), index=dates)
    v_m = pd.Series(rng.uniform(5e6, 15e6, n), index=dates)

    p_a_bad = p_a.copy()
    v_a_bad = v_a.copy()
    p_a_bad.iloc[4] = -1.0
    v_a_bad.iloc[9] = -500.0
    p_a_bad.iloc[15] = np.inf

    receipt = evaluate_pastor_stambaugh_profile(
        ticker="AAPL",
        asset_prices=p_a_bad.iloc[::-1],
        asset_volumes=v_a_bad.iloc[::-1],
        benchmark_prices=p_m.iloc[::-1],
        benchmark_volumes=v_m.iloc[::-1],
        lookback_window=40,
    )
    assert receipt.verify_integrity() is True
    assert np.isfinite(receipt.liquidity_beta)

    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_pastor_stambaugh_profile("AAPL", p_a, v_a, benchmark_prices=p_m, benchmark_volumes=v_m, lookback_window=True)  # type: ignore[arg-type]

    df_bench = pd.DataFrame({
        "session_date": [d.strftime("%Y-%m-%d") for d in dates],
        "adj_close": p_m.values,
        "volume": v_m.values,
    })
    with patch("src.data.db.get_observations", return_value=df_bench):
        r_sorted = evaluate_pastor_stambaugh_profile("AAPL", p_a.values, v_a.values, lookback_window=40)
    with patch("src.data.db.get_observations", return_value=df_bench.iloc[::-1]):
        r_unsorted = evaluate_pastor_stambaugh_profile("AAPL", p_a.values, v_a.values, lookback_window=40)
    assert r_sorted.liquidity_beta == pytest.approx(r_unsorted.liquidity_beta, rel=1e-9)
    assert r_unsorted.verify_integrity() is True
