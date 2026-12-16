"""Track 51 regression tests: Calibration & IC drift non-finite, object-dtype, and parameter guards."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.calibration import (
    calculate_winkler_score,
    compute_conformal_prediction_interval,
    evaluate_interval_calibration,
)
from src.analytics.drift import calculate_information_coefficient_drift


def test_calibration_guards_nan_alpha_conformal_inputs_and_corrupt_rows() -> None:
    """Reject NaN alpha / invalid conformal args and filter +/-inf and string rows in calibration audit."""
    with pytest.raises(ValueError, match="Alpha must be finite"):
        calculate_winkler_score(95.0, 105.0, 100.0, alpha=float("nan"))

    with pytest.raises(ValueError, match="origin_price must be finite and > 0"):
        compute_conformal_prediction_interval(0.0, 0.01, np.array([0.01] * 10))
    with pytest.raises(ValueError, match="expected_return must be finite"):
        compute_conformal_prediction_interval(100.0, float("nan"), np.array([0.01] * 10))
    with pytest.raises(ValueError, match="confidence_level must be finite"):
        compute_conformal_prediction_interval(100.0, 0.01, np.array([0.01] * 10), confidence_level=1.0)

    # Object-dtype + +/-inf rows must be filtered cleanly without TypeError or Inf Winkler score
    df = pd.DataFrame(
        {
            "ticker": ["AAPL"] * 8,
            "horizon_type": ["5_SESSIONS"] * 8,
            "lower_bound": ["95.0", "96.0", "97.0", "98.0", "99.0", "100.0", np.inf, "bad"],
            "upper_bound": ["105.0", "106.0", "107.0", "108.0", "109.0", "110.0", np.inf, "bad"],
            "actual_price": ["100.0", "101.0", "102.0", "103.0", "104.0", "105.0", 100.0, "bad"],
        }
    )
    receipt = evaluate_interval_calibration(df, confidence_level=0.80)
    assert receipt.sample_size == 6
    assert math.isfinite(receipt.mean_winkler_score)
    assert math.isfinite(receipt.mean_interval_width)
    assert receipt.empirical_coverage_pct == 100.0


def test_ic_drift_validates_window_and_filters_inf_and_object_rows() -> None:
    """Reject window < 1 and filter +/-inf / non-numeric prediction rows without collapsing global IC."""
    with pytest.raises(ValueError, match="window must be >= 1"):
        calculate_information_coefficient_drift(pd.DataFrame(), window=0)

    n = 12
    orig = np.full(n, 100.0)
    signal = np.linspace(-0.05, 0.05, n)
    pred = orig * (1.0 + signal)
    actual = orig * (1.0 + signal * 0.9)

    df = pd.DataFrame(
        {
            "ticker": ["MSFT"] * (n + 2),
            "target_session_date": pd.date_range("2025-01-01", periods=n + 2, freq="B").strftime("%Y-%m-%d"),
            "origin_price": list(orig.astype(str)) + ["100.0", "bad"],
            "predicted_price": list(pred.astype(str)) + [np.inf, "bad"],
            "actual_price": list(actual.astype(str)) + ["101.0", "bad"],
        }
    )
    receipt = calculate_information_coefficient_drift(df, window=5)
    assert receipt.sample_size == n
    assert math.isfinite(receipt.mean_ic)
    assert receipt.mean_ic > 0.95
    assert receipt.mean_rank_ic > 0.95
