"""Track 81 regression tests for Risk-Managed Momentum and Kyle Price Impact hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.price_impact import (
    compute_square_root_impact,
    estimate_kyle_lambda,
    evaluate_price_impact_profile,
)
from src.analytics.risk_managed_momentum import (
    calculate_risk_managed_momentum,
    evaluate_momentum_risk_profile,
)


def test_rmm_handles_single_column_flat_prices_and_validates_params(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track81-test-secret-key-0123456789")

    for bad_w in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="lookback_mom"):
            calculate_risk_managed_momentum([0.01] * 30, lookback_mom=bad_w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lookback_vol"):
        calculate_risk_managed_momentum([0.01] * 30, lookback_vol=1)
    with pytest.raises(ValueError, match="target_vol"):
        calculate_risk_managed_momentum([0.01] * 30, target_vol=float("nan"))
    with pytest.raises(ValueError, match="max_leverage"):
        calculate_risk_managed_momentum([0.01] * 30, max_leverage=0.0)

    # Single-column DataFrame without session_date, flat prices + inf corruption
    prices = [100.0] * 60
    prices[10] = float("inf")
    prices[20] = 0.0
    df = pd.DataFrame({"adj_close": prices})
    rec = evaluate_momentum_risk_profile(df, ticker="FLAT")
    assert math.isfinite(rec.raw_momentum_skewness)
    assert math.isfinite(rec.rmm_skewness)
    assert math.isfinite(rec.rmm_max_drawdown_pct)
    assert rec.verify_integrity() is True


def test_price_impact_sanitizes_inf_sorts_chronologically_and_validates_bounds(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track81-test-secret-key-0123456789")

    dates = pd.date_range("2025-01-02", periods=40, freq="B")
    rng = np.random.default_rng(81)
    prices = pd.Series(100.0 + np.cumsum(rng.normal(0.05, 1.0, 40)), index=dates)
    volumes = pd.Series(rng.uniform(500_000, 2_000_000, 40), index=dates)

    for bad_w in (True, 0, -5, 10, 20.5):
        with pytest.raises(ValueError, match="window"):
            estimate_kyle_lambda(prices, volumes, window=bad_w)  # type: ignore[arg-type]

    # Unsorted index + inf corruption must still produce finite signed receipt
    prices_corrupt = prices.iloc[::-1].copy()
    prices_corrupt.iloc[3] = np.inf
    volumes_corrupt = volumes.iloc[::-1].copy()
    volumes_corrupt.iloc[7] = -100.0

    rec = evaluate_price_impact_profile("AAPL", prices_corrupt, volumes_corrupt, window=30)
    assert math.isfinite(rec.kyle_lambda_pct_per_million)
    assert math.isfinite(rec.market_depth_millions)
    assert rec.verify_integrity() is True

    # Square-root impact clamps negative volatility to 0.0 bps
    assert compute_square_root_impact(-0.02, 1_000_000.0, 0.01) == 0.0
