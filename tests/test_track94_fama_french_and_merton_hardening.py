"""Track 94: Fama-French & Merton Structural Credit Hardening Tests."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.analytics.fama_french import (
    construct_synthetic_factor_proxies,
    evaluate_fama_french_carhart_attribution,
    evaluate_fama_french_profile,
)
from src.analytics.merton_credit import (
    classify_merton_distress_regime,
    compute_rolling_distance_to_default,
    evaluate_merton_credit_profile,
    solve_merton_model,
)


def test_fama_french_synthetic_proxies_validation() -> None:
    """Reject non-integer/bool/negative seed and non-finite market returns."""
    rm = np.array([0.01, -0.01, 0.005])
    with pytest.raises(ValueError, match="seed"):
        construct_synthetic_factor_proxies(rm, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        construct_synthetic_factor_proxies(rm, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        construct_synthetic_factor_proxies(rm, seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        construct_synthetic_factor_proxies(np.array([0.01, np.nan, 0.02]))
    with pytest.raises(ValueError, match="non-empty"):
        construct_synthetic_factor_proxies(np.array([]))


def test_fama_french_attribution_filters_non_finite_and_validates_factors() -> None:
    """Pairwise-filter NaN/inf returns without SVD crash and reject missing factor columns."""
    rng = np.random.default_rng(42)
    rm = rng.normal(0.0005, 0.01, 40)
    ri = 1.2 * rm + rng.normal(0.0, 0.003, 40)
    ri[3] = np.nan
    rm[7] = np.inf
    ri[11] = -np.inf

    res = evaluate_fama_french_carhart_attribution(ri, rm, risk_free_rate_ann=0.04)
    assert np.isfinite(res[0])
    assert np.isfinite(res[4]["Market (MKT-RF)"].beta)

    bad_factors = pd.DataFrame({"SMB": np.zeros(40), "HML": np.zeros(40)})
    with pytest.raises(ValueError, match="missing required columns"):
        evaluate_fama_french_carhart_attribution(ri, rm, factor_df=bad_factors)

    with pytest.raises(ValueError, match="risk_free_rate_ann"):
        evaluate_fama_french_carhart_attribution(ri, rm, risk_free_rate_ann=True)  # type: ignore[arg-type]


def test_fama_french_profile_sanitizes_prices_and_validates_params() -> None:
    """Sanitize non-positive/inf prices, sort DatetimeIndex, and reject bool/float lookback."""
    rng = np.random.default_rng(7)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    prices = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.012, n)), index=dates)
    bench = pd.Series(400.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.009, n)), index=dates)

    # Inject corrupt prices and reverse order
    prices_corrupt = prices.copy()
    prices_corrupt.iloc[5] = 0.0
    prices_corrupt.iloc[10] = -5.0
    prices_corrupt.iloc[15] = np.inf
    prices_corrupt = prices_corrupt.iloc[::-1]

    receipt = evaluate_fama_french_profile(
        ticker="AAPL",
        asset_prices=prices_corrupt,
        benchmark_prices=bench.iloc[::-1],
        lookback_window=30,
    )
    assert receipt.verify_integrity() is True
    assert np.isfinite(receipt.market_beta)

    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_fama_french_profile("AAPL", prices, bench, lookback_window=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_fama_french_profile("AAPL", prices, bench, lookback_window=30.5)  # type: ignore[arg-type]

    # Short benchmark must raise clean ValueError instead of DataFrame length mismatch
    with pytest.raises(ValueError, match="Insufficient benchmark return history"):
        evaluate_fama_french_profile("AAPL", prices, bench.iloc[:10], lookback_window=30)


def test_merton_regime_and_solver_validation() -> None:
    """Reject NaN/bool/negative debt/negative vol/non-finite drift in Merton solver."""
    with pytest.raises(ValueError, match="distance_to_default"):
        classify_merton_distress_regime(float("nan"))
    with pytest.raises(ValueError, match="distance_to_default"):
        classify_merton_distress_regime(True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="debt_value must be non-negative"):
        solve_merton_model(equity_value=1e8, equity_volatility=0.25, debt_value=-10.0)
    with pytest.raises(ValueError, match="equity_volatility must be non-negative"):
        solve_merton_model(equity_value=1e8, equity_volatility=-0.1, debt_value=5e7)
    with pytest.raises(ValueError, match="asset_drift"):
        solve_merton_model(
            equity_value=1e8,
            equity_volatility=0.25,
            debt_value=5e7,
            asset_drift=float("nan"),
        )
    with pytest.raises(ValueError, match="horizon_years"):
        solve_merton_model(
            equity_value=1e8,
            equity_volatility=0.25,
            debt_value=5e7,
            horizon_years=True,  # type: ignore[arg-type]
        )


def test_merton_rolling_and_profile_sanitization_and_db_sorting() -> None:
    """Sanitize non-positive/inf prices, sort unsorted DB rows, and validate rolling bounds."""
    rng = np.random.default_rng(11)
    n = 55
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n))), index=dates)
    prices.iloc[3] = np.inf
    prices.iloc[8] = -10.0

    df_roll = compute_rolling_distance_to_default(
        prices=prices.iloc[::-1],
        debt_value=5e9,
        shares_outstanding=1e8,
        lookback_window=20,
    )
    assert not df_roll.empty
    assert df_roll.index.is_monotonic_increasing
    assert np.all(np.isfinite(df_roll["distance_to_default"].to_numpy()))

    with pytest.raises(ValueError, match="lookback_window"):
        compute_rolling_distance_to_default(prices, debt_value=5e9, lookback_window=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shares_outstanding"):
        compute_rolling_distance_to_default(prices, debt_value=5e9, shares_outstanding=0.0)
    with pytest.raises(ValueError, match="Insufficient price observations"):
        compute_rolling_distance_to_default(prices.iloc[:20], debt_value=5e9, lookback_window=20)

    # Unsorted DB observations must be chronologically sorted so spot price is the latest session
    df_obs = pd.DataFrame({
        "session_date": [f"2025-01-{i + 1:02d}" for i in range(30)],
        "adj_close": [100.0 + i for i in range(30)],
    }).iloc[::-1]
    with patch("src.data.db.get_observations", return_value=df_obs):
        receipt = evaluate_merton_credit_profile(
            ticker="AAPL",
            debt_value=1e9,
            shares_outstanding=1e8,
            lookback_window=20,
        )
    # Latest session price is 129.0 -> equity_value = 12.9B (not 100.0 * 1e8 = 10B)
    assert receipt.equity_value == pytest.approx(129.0 * 1e8)
    assert receipt.verify_integrity() is True
