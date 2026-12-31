"""Track 118: Feature Builder & Fractional Differentiation Hardening Tests."""

import numpy as np
import pandas as pd
import pytest

from src.features.builder import build_feature_matrix
from src.features.fracdiff import (
    augmented_dickey_fuller_test,
    evaluate_fracdiff_profile,
    find_optimal_d,
    fractional_differentiation_ffd,
    get_fractional_weights,
)


def test_build_feature_matrix_sanitizes_non_positive_prices_and_inf_ohlc() -> None:
    """Non-positive adj_close and inf/negative OHLC rows must be neutralized without poisoning features."""
    rng = np.random.default_rng(118)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, n)))
    df = pd.DataFrame({
        "session_date": [d.strftime("%Y-%m-%d") for d in dates],
        "open": close * 0.998,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "adj_close": close,
        "volume": rng.uniform(5e5, 2e6, n),
    })

    # Inject corrupt non-positive price and inf/inverted OHLC
    df.loc[5, "adj_close"] = 0.0
    df.loc[8, "adj_close"] = -12.0
    df.loc[12, "high"] = np.inf
    df.loc[14, "low"] = -5.0

    feat_df, cols = build_feature_matrix(df, include_target=False)
    assert not feat_df.empty
    assert np.all(np.isfinite(feat_df[cols].to_numpy(dtype=float)))
    assert np.all(feat_df["gk_vol_21"].to_numpy(dtype=float) >= 0.0)


def test_fracdiff_rejects_bool_and_non_integral_and_sorts_datetime_index() -> None:
    """Reject bool/non-integral parameters and sort unsorted DatetimeIndex before FFD convolution."""
    with pytest.raises(ValueError, match="order d"):
        get_fractional_weights(d=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threshold"):
        get_fractional_weights(d=0.4, threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_l"):
        get_fractional_weights(d=0.4, max_l=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_l"):
        get_fractional_weights(d=0.4, max_l=10.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="ADF lags"):
        augmented_dickey_fuller_test(np.arange(40, dtype=float), lags=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ADF lags"):
        augmented_dickey_fuller_test(np.arange(40, dtype=float), lags=1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="d_step"):
        find_optimal_d(np.arange(40, dtype=float), d_step=True)  # type: ignore[arg-type]

    rng = np.random.default_rng(118)
    n = 80
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n))), index=dates)

    with pytest.raises(ValueError, match="target_d"):
        evaluate_fracdiff_profile("AAPL", prices, auto_d=False, target_d=True)  # type: ignore[arg-type]

    # Unsorted DatetimeIndex must yield identical causal FFD output as sorted series
    ffd_sorted = fractional_differentiation_ffd(prices, d=0.4, threshold=1e-2)
    ffd_unsorted = fractional_differentiation_ffd(prices.iloc[::-1], d=0.4, threshold=1e-2)
    assert ffd_unsorted.index.is_monotonic_increasing
    pd.testing.assert_series_equal(ffd_sorted, ffd_unsorted)
