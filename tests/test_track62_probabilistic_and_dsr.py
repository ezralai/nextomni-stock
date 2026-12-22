"""Track 62 regression tests: Probabilistic scorecard & Deflated Sharpe Ratio bounds."""

import math
import numpy as np
import pandas as pd
import pytest

from src.evaluation.deflated_sharpe import (
    compute_expected_maximum_sharpe,
    compute_min_track_record_length,
)
from src.evaluation.probabilistic import evaluate_probabilistic_forecasts


def test_evaluate_probabilistic_forecasts_validates_confidence_and_filters_corrupt_intervals() -> None:
    """Reject invalid nominal_confidence and filter +/-inf, object strings, and inverted lower > upper rows."""
    with pytest.raises(ValueError, match="nominal_confidence must be finite"):
        evaluate_probabilistic_forecasts(pd.DataFrame(), nominal_confidence=1.0)
    with pytest.raises(ValueError, match="nominal_confidence must be finite"):
        evaluate_probabilistic_forecasts(pd.DataFrame(), nominal_confidence=float("nan"))

    df = pd.DataFrame(
        {
            "ticker": ["JPM"] * 7,
            "actual_price": ["100.0", "101.0", "102.0", "103.0", np.inf, "bad", "100.0"],
            "predicted_price": ["100.5", "100.8", "101.5", "102.8", "100.0", "bad", "100.0"],
            "lower_bound": ["98.0", "99.0", "100.0", "101.0", "98.0", "bad", "105.0"],
            "upper_bound": ["103.0", "104.0", "105.0", "106.0", "103.0", "bad", "95.0"],
        }
    )
    receipt = evaluate_probabilistic_forecasts(df, nominal_confidence=0.80)
    # Only the first 4 rows are finite, numeric, and ordered (lower <= upper)
    assert receipt.sample_size == 4
    assert math.isfinite(receipt.mean_crps)
    assert math.isfinite(receipt.mean_winkler_score_80)
    assert receipt.mean_winkler_score_80 > 0.0


def test_deflated_sharpe_helpers_guard_nan_variance_and_invalid_alpha() -> None:
    """NaN trial_variance falls back to benchmark_sr; invalid alpha raises ValueError in MinTRL."""
    assert compute_expected_maximum_sharpe(num_trials=10, trial_variance=float("nan"), benchmark_sr_daily=0.05) == 0.05

    with pytest.raises(ValueError, match="alpha must be finite"):
        compute_min_track_record_length(0.1, 0.0, 0.0, 3.0, alpha=0.0)
    with pytest.raises(ValueError, match="alpha must be finite"):
        compute_min_track_record_length(0.1, 0.0, 0.0, 3.0, alpha=float("nan"))
    assert math.isinf(compute_min_track_record_length(float("nan"), 0.0, 0.0, 3.0))
