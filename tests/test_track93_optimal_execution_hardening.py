"""Track 93 regression tests for Almgren-Chriss optimal_execution hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.optimal_execution import (
    compute_almgren_chriss_trajectory,
    estimate_market_impact_parameters,
    evaluate_execution_frontier,
    evaluate_optimal_execution_plan,
)


def test_optimal_execution_sanitizes_inf_nan_and_trailing_corrupt_prices(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track93-test-secret-key-0123456789")
    rng = np.random.default_rng(93)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, 30))))
    volumes = pd.Series(rng.uniform(500_000, 1_500_000, 30))

    # Inject inf, NaN, and trailing corrupt price
    prices.iloc[5] = np.inf
    prices.iloc[-1] = np.nan
    volumes.iloc[7] = np.nan

    vol_pct, adv, gamma, eta = estimate_market_impact_parameters(prices, volumes)
    assert all(math.isfinite(v) and v > 0 for v in (vol_pct, adv, gamma, eta))

    rec = evaluate_optimal_execution_plan(
        ticker="AAPL",
        target_shares=50_000,
        execution_days=5,
        risk_aversion_lambda=1e-6,
        prices=prices,
        volumes=volumes,
    )
    assert math.isfinite(rec.initial_price) and rec.initial_price > 0
    assert math.isfinite(rec.expected_total_shortfall_bps)
    assert rec.verify_integrity() is True


def test_optimal_execution_rejects_nan_bool_and_float_bounds():
    for bad_days in (True, 0, -1, 2.5):
        with pytest.raises(ValueError, match="Execution days"):
            compute_almgren_chriss_trajectory(
                target_shares=10_000,
                execution_days=bad_days,  # type: ignore[arg-type]
                initial_price=150.0,
                daily_volatility_pct=1.5,
                daily_volume=1_000_000,
            )

    with pytest.raises(ValueError, match="initial_price"):
        compute_almgren_chriss_trajectory(10_000, 5, float("nan"), 1.5, 1_000_000)

    with pytest.raises(ValueError, match="num_points"):
        evaluate_execution_frontier(10_000, 5, 150.0, 1.5, 1_000_000, num_points=1)
