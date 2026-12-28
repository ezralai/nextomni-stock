"""Track 69 regression tests for EDA numerical sanitization and splitter parameter hardening."""

import math
import warnings
import numpy as np
import pandas as pd
import pytest

from src.analytics.eda import compute_stock_analytics
from src.models.splitter import align_forecasting_target, chronological_train_test_split


def test_eda_sanitizes_inf_nan_edge_prices_and_optional_columns_without_warnings():
    """Verify compute_stock_analytics handles +/-inf, edge NaN, zero prices, and omitted metadata cleanly."""
    df = pd.DataFrame(
        {
            "session_date": ["2025-01-06", "2025-01-02", "2025-01-03", "2025-01-07", "2025-01-08"],
            "adj_close": [105.0, np.nan, 0.0, np.inf, 110.0],
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enhanced, stats = compute_stock_analytics(df)

    runtime_or_future = [
        w for w in caught if issubclass(w.category, (RuntimeWarning, FutureWarning))
    ]
    assert not runtime_or_future, f"Unexpected warnings: {runtime_or_future}"
    assert stats.ticker == "UNKNOWN"
    assert stats.exchange == "UNKNOWN"
    assert stats.avg_daily_volume == 0.0
    assert math.isfinite(stats.first_price) and math.isfinite(stats.last_price)
    assert math.isfinite(stats.min_price) and math.isfinite(stats.max_price)
    assert math.isfinite(stats.mean_price)
    assert math.isfinite(stats.cumulative_return_pct)
    assert math.isfinite(stats.annualized_return_pct)
    assert enhanced["session_date"].is_monotonic_increasing


def test_eda_rejects_missing_required_columns_and_all_corrupt_prices():
    df_missing = pd.DataFrame({"adj_close": [100.0, 101.0]})
    with pytest.raises(ValueError, match="session_date"):
        compute_stock_analytics(df_missing)

    df_corrupt = pd.DataFrame(
        {
            "session_date": ["2025-01-02", "2025-01-03", "2025-01-06"],
            "adj_close": [np.nan, np.inf, -np.inf],
        }
    )
    with pytest.raises(ValueError, match="at least 2 finite price"):
        compute_stock_analytics(df_corrupt)


def test_splitter_rejects_bool_and_float_horizon_or_purge_gap():
    df = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-02", periods=12, freq="B").strftime("%Y-%m-%d"),
            "adj_close": [100.0 + i for i in range(12)],
        }
    )
    for bad_horizon in (True, False, 1.5):
        with pytest.raises(ValueError, match="horizon_sessions"):
            align_forecasting_target(df, horizon_sessions=bad_horizon)  # type: ignore[arg-type]

    for bad_purge in (True, False, 1.5):
        with pytest.raises(ValueError, match="purge_gap"):
            chronological_train_test_split(df, train_ratio=0.8, purge_gap=bad_purge)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="train_ratio"):
        chronological_train_test_split(df, train_ratio=True)  # type: ignore[arg-type]
