"""Track 47 regression tests: CPCV strict zero-leakage boundary purging & parameter bounds."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cpcv import (
    compute_probability_of_backtest_overfitting,
    evaluate_cpcv_profile,
    generate_combinatorial_splits,
    get_train_test_purged_embargoed_indices,
)


def test_cpcv_purges_exact_boundary_sample_whose_label_hits_test_start() -> None:
    """Every training sample i < start with i + horizon >= start must be purged (zero target leakage)."""
    # Case 1: horizon = 1 -> sample start-1 has label P_{start}, MUST be purged
    train_1, test_1, purged_1 = get_train_test_purged_embargoed_indices(
        n_samples=100,
        test_block_ranges=[(40, 60)],
        horizon_sessions=1,
        embargo_sessions=0,
    )
    assert 39 not in train_1
    assert 38 in train_1
    assert purged_1 == 1
    assert np.array_equal(test_1, np.arange(40, 60))

    # Case 2: horizon = 3 -> samples 37, 38, 39 have labels at 40, 41, 42 -> ALL must be purged
    train_3, _, purged_3 = get_train_test_purged_embargoed_indices(
        n_samples=100,
        test_block_ranges=[(40, 60)],
        horizon_sessions=3,
        embargo_sessions=2,
    )
    for leaked_idx in (37, 38, 39):
        assert leaked_idx not in train_3
    assert 36 in train_3
    assert 60 not in train_3 and 61 not in train_3
    assert 62 in train_3
    assert purged_3 == 5


def test_cpcv_rejects_invalid_split_and_regularization_parameters() -> None:
    """Invalid horizon, group counts, embargo_pct, and non-positive alpha raise ValueError."""
    with pytest.raises(ValueError, match="horizon_sessions must be >= 1"):
        get_train_test_purged_embargoed_indices(100, [(20, 40)], horizon_sessions=0, embargo_sessions=1)
    with pytest.raises(ValueError, match="embargo_sessions must be >= 0"):
        get_train_test_purged_embargoed_indices(100, [(20, 40)], horizon_sessions=1, embargo_sessions=-1)

    with pytest.raises(ValueError, match="num_groups must be >= 2"):
        generate_combinatorial_splits(100, num_groups=1, test_groups=0)
    with pytest.raises(ValueError, match="test_groups must be >= 1"):
        generate_combinatorial_splits(100, num_groups=4, test_groups=0)
    with pytest.raises(ValueError, match="embargo_pct"):
        generate_combinatorial_splits(100, num_groups=4, test_groups=1, embargo_pct=-0.1)
    with pytest.raises(ValueError, match="embargo_pct"):
        generate_combinatorial_splits(100, num_groups=4, test_groups=1, embargo_pct=1.0)

    rng = np.random.default_rng(11)
    n = 150
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    df = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": np.full(n, 1e6),
        }
    )
    with pytest.raises(ValueError, match="alpha must be > 0"):
        evaluate_cpcv_profile("AAPL", df, alpha=0.0)


def test_pbo_filters_non_finite_path_metrics() -> None:
    """NaN and +/-inf path scores are excluded before ranking instead of treated as top ranks."""
    clean = [1.5, 1.0, 0.5, -0.5]
    with_corrupt = [1.5, float("nan"), 1.0, float("inf"), 0.5, float("-inf"), -0.5]
    assert compute_probability_of_backtest_overfitting(with_corrupt) == pytest.approx(
        compute_probability_of_backtest_overfitting(clean)
    )
    assert compute_probability_of_backtest_overfitting([float("nan"), float("inf")]) == 0.0
