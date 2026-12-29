"""Track 75 regression tests for causality & cointegration hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.causality import (
    align_time_series,
    compute_cointegration_spread_zscore,
    evaluate_engle_granger_cointegration,
    evaluate_granger_causality,
)


def test_align_time_series_sorts_chronologically_and_filters_inf():
    idx = ["2025-01-06", "2025-01-02", "2025-01-03", "2025-01-07"]
    s1 = pd.Series([103.0, 100.0, np.inf, 104.0], index=idx)
    s2 = pd.Series([203.0, 200.0, 201.0, -np.inf], index=idx)
    a1, a2 = align_time_series(s1, s2)
    assert list(a1.index) == ["2025-01-02", "2025-01-06"]
    assert list(a2.index) == ["2025-01-02", "2025-01-06"]
    assert np.all(np.isfinite(a1.to_numpy()))
    assert np.all(np.isfinite(a2.to_numpy()))


def test_cointegration_p_value_is_strictly_bounded_in_zero_one_for_non_cointegrated_series():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-02", periods=120, freq="B")
    # Independent random walks (non-cointegrated, adf_stat > -3.04)
    p1 = pd.Series(100.0 + np.cumsum(rng.normal(0.05, 1.0, 120)), index=dates)
    p2 = pd.Series(100.0 + np.cumsum(rng.normal(-0.05, 1.0, 120)), index=dates)

    rec = evaluate_engle_granger_cointegration(p1, p2, ticker_1="RW1", ticker_2="RW2")
    assert math.isfinite(rec.p_value_approx)
    assert 0.0 <= rec.p_value_approx <= 1.0


def test_granger_and_spread_zscore_reject_invalid_parameters():
    dates = pd.date_range("2025-01-02", periods=40, freq="B")
    s1 = pd.Series(np.linspace(100.0, 120.0, 40), index=dates)
    s2 = pd.Series(np.linspace(50.0, 60.0, 40), index=dates)

    for bad_lag in (True, 0, -2, 1.5):
        with pytest.raises(ValueError, match="max_lag"):
            evaluate_granger_causality(s1, s2, max_lag=bad_lag)  # type: ignore[arg-type]

    for bad_win in (True, 1, 0, -5, 5.5):
        with pytest.raises(ValueError, match="rolling_window"):
            compute_cointegration_spread_zscore(s1, s2, hedge_ratio=1.0, rolling_window=bad_win)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="hedge_ratio"):
        compute_cointegration_spread_zscore(s1, s2, hedge_ratio=float("nan"))

    with pytest.raises(ValueError, match="intercept"):
        compute_cointegration_spread_zscore(s1, s2, hedge_ratio=1.0, intercept=float("inf"))
