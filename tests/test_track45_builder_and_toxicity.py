"""Track 45 regression tests: Feature builder & VPIN toxicity hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.features.builder import (
    ALL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    build_feature_matrix,
)
from src.features.toxicity import (
    calculate_vpin_series,
    classify_bulk_volume,
    evaluate_flow_toxicity,
)


def _make_ohlcv(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n)))
    return pd.DataFrame(
        {
            "session_date": dates,
            "open": prices * 0.998,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "close": prices,
            "adj_close": prices,
            "volume": rng.uniform(1e6, 2e6, size=n),
        }
    )


def test_build_feature_matrix_validates_columns_and_returns_copy() -> None:
    """Missing required columns raise ValueError, and returned column list cannot mutate globals."""
    df = _make_ohlcv(40)
    with pytest.raises(ValueError, match="missing required columns"):
        build_feature_matrix(df.drop(columns=["volume"]), include_target=False)

    orig_base_len = len(FEATURE_COLUMNS)
    orig_all_len = len(ALL_FEATURE_COLUMNS)

    _, cols_base = build_feature_matrix(df, include_target=False, include_microstructure=False)
    cols_base.append("mutated_col")
    assert len(FEATURE_COLUMNS) == orig_base_len

    _, cols_all = build_feature_matrix(df, include_target=False, include_microstructure=True)
    cols_all.append("mutated_col")
    assert len(ALL_FEATURE_COLUMNS) == orig_all_len


def test_build_feature_matrix_neutralizes_inf_and_negative_volume() -> None:
    """A single +inf price bar must not poison tail EWM features, and negative volume clamps to 0."""
    df = _make_ohlcv(70)
    df.loc[5, "adj_close"] = np.inf
    df.loc[40, "volume"] = -5000.0

    feat_df, cols = build_feature_matrix(df, include_target=False)
    # Tail sessions after warm-up survive and remain finite
    assert len(feat_df) >= 20
    assert np.all(np.isfinite(feat_df[cols].to_numpy(dtype=float)))
    assert (feat_df["volume_ratio_20"] >= 0.0).all()


def test_calculate_vpin_series_preserves_values_for_non_range_index() -> None:
    """DatetimeIndex / sliced Series inputs must match numpy array VPIN instead of collapsing to 0."""
    rng = np.random.default_rng(7)
    n = 40
    prices_arr = 100.0 * np.exp(np.cumsum(rng.normal(-0.02, 0.01, size=n)))
    vols_arr = rng.uniform(1e5, 5e5, size=n)

    dt_idx = pd.date_range("2025-01-01", periods=n, freq="B")
    p_series = pd.Series(prices_arr, index=dt_idx)
    v_series = pd.Series(vols_arr, index=dt_idx)

    vpin_arr = calculate_vpin_series(prices_arr, vols_arr, window=10)
    vpin_ser = calculate_vpin_series(p_series, v_series, window=10)

    assert vpin_ser.iloc[-1] > 0.0
    np.testing.assert_allclose(vpin_ser.to_numpy(), vpin_arr.to_numpy(), atol=1e-12)


def test_toxicity_validates_window_lengths_and_sanitizes_inf() -> None:
    """Reject window < 1 or length mismatch, and sanitize +/-inf without producing NaN imbalance."""
    with pytest.raises(ValueError, match="window must be >= 1"):
        classify_bulk_volume([100.0, 101.0], [1000.0, 1200.0], window=0)
    with pytest.raises(ValueError, match="equal length"):
        classify_bulk_volume([100.0, 101.0, 102.0], [1000.0, 1200.0], window=5)
    with pytest.raises(ValueError, match="window must be >= 1"):
        evaluate_flow_toxicity(_make_ohlcv(20), ticker="AAPL", window=0)

    v_b, v_s, imb = classify_bulk_volume(
        [100.0, np.inf, 102.0, 99.0, 101.0],
        [1000.0, np.inf, 2000.0, 1500.0, 1800.0],
        window=3,
    )
    assert np.all(np.isfinite(v_b.to_numpy()))
    assert np.all(np.isfinite(v_s.to_numpy()))
    assert np.all(np.isfinite(imb.to_numpy()))

    # Missing session_date + inf bar in evaluate_flow_toxicity stays finite
    df_no_date = pd.DataFrame(
        {
            "adj_close": [100.0 + i for i in range(25)] + [np.inf],
            "volume": [1000.0] * 25 + [np.inf],
        }
    )
    receipt = evaluate_flow_toxicity(df_no_date, ticker="AAPL", window=10)
    assert math.isfinite(receipt.latest_vpin)
    assert 0.0 <= receipt.latest_vpin <= 1.0
