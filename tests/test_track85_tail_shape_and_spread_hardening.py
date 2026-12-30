"""Track 85 regression tests for Tail Shape and Effective Spread hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.effective_spread import (
    compute_roll_effective_spread,
    compute_roll_serial_covariance,
    evaluate_effective_spread_profile,
)
from src.analytics.tail_shape import evaluate_tail_shape_profile


def test_tail_shape_sanitizes_inf_zero_prices_and_validates_window(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track85-test-secret-key-0123456789")
    rng = np.random.default_rng(85)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, 50))))
    prices.iloc[5] = np.inf
    prices.iloc[12] = 0.0

    rec = evaluate_tail_shape_profile("AAPL", prices, window=40)
    assert math.isfinite(rec.moors_quantile_kurtosis)
    assert math.isfinite(rec.bowley_quantile_skewness)
    assert math.isfinite(rec.hogg_tail_weight)
    assert rec.verify_integrity() is True

    for bad_w in (True, 0, -5, 40.5):
        with pytest.raises(ValueError, match="window"):
            evaluate_tail_shape_profile("AAPL", prices, window=bad_w)  # type: ignore[arg-type]


def test_effective_spread_sanitizes_inf_nan_and_validates_window(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track85-test-secret-key-0123456789")

    assert math.isfinite(compute_roll_serial_covariance(np.array([0.1, -0.2, np.nan, np.inf, 0.15])))
    roll_res = compute_roll_effective_spread([100.0, 100.2, np.nan, 0.0, np.inf, 99.9, 100.3])
    assert all(math.isfinite(v) for v in roll_res[:3])

    rng = np.random.default_rng(85)
    prices = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 0.5, 40)))
    high = prices + 1.0
    low = prices - 1.0
    prices.iloc[5] = np.inf
    prices.iloc[10] = 0.0

    rec = evaluate_effective_spread_profile("AAPL", prices, high=high, low=low, window=21)
    assert math.isfinite(rec.roll_spread_pct)
    assert math.isfinite(rec.corwin_schultz_spread_pct)
    assert math.isfinite(rec.composite_round_trip_bps)
    assert rec.verify_integrity() is True

    for bad_w in (True, 5, 21.5):
        with pytest.raises(ValueError, match="Lookback window must be at least 10 sessions"):
            evaluate_effective_spread_profile("AAPL", prices, window=bad_w)  # type: ignore[arg-type]
