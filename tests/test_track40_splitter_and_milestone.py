"""Track 40 regression tests for temporal splitter anti-leakage ordering and bounds."""

import pandas as pd
import pytest

from src.models.splitter import align_forecasting_target, chronological_train_test_split


def test_align_forecasting_target_rejects_non_positive_horizon_and_missing_columns():
    df = pd.DataFrame(
        {
            "session_date": ["2025-01-02", "2025-01-03", "2025-01-06"],
            "adj_close": [100.0, 101.0, 102.0],
        }
    )
    with pytest.raises(ValueError, match="horizon_sessions must be >= 1"):
        align_forecasting_target(df, horizon_sessions=0)
    with pytest.raises(ValueError, match="horizon_sessions must be >= 1"):
        align_forecasting_target(df, horizon_sessions=-1)
    with pytest.raises(ValueError, match="adj_close"):
        align_forecasting_target(df.drop(columns=["adj_close"]), horizon_sessions=1)


def test_chronological_train_test_split_sorts_unsorted_dates_and_rejects_nan_ratio():
    # Pass intentionally reversed dates to verify zero future-to-train leakage
    unsorted = pd.DataFrame(
        {
            "session_date": [f"2025-01-{day:02d}" for day in range(20, 0, -1)],
            "adj_close": [float(100 + day) for day in range(20, 0, -1)],
        }
    )
    train_df, test_df = chronological_train_test_split(unsorted, train_ratio=0.75, purge_gap=2)
    assert train_df["session_date"].max() < test_df["session_date"].min()
    assert train_df["session_date"].is_monotonic_increasing
    assert test_df["session_date"].is_monotonic_increasing

    with pytest.raises(ValueError, match="train_ratio"):
        chronological_train_test_split(unsorted, train_ratio=float("nan"))
