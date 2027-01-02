"""Track 122: Hardening src/analytics/calibration.py & src/analytics/drift.py."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.calibration import (
    calculate_winkler_score,
    compute_conformal_prediction_interval,
    compute_conformal_quantile,
    evaluate_interval_calibration,
)
from src.analytics.drift import calculate_information_coefficient_drift


def _sample_calibration_df(n: int = 12) -> pd.DataFrame:
    y = np.linspace(100.0, 112.0, n)
    return pd.DataFrame(
        {
            "ticker": ["AAPL"] * n,
            "horizon_type": ["1D"] * n,
            "lower_bound": y - 2.0,
            "upper_bound": y + 2.0,
            "actual_price": y,
        }
    )


def _sample_drift_df(n: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(122)
    orig = np.full(n, 100.0)
    pred_ret = rng.normal(0.002, 0.01, size=n)
    real_ret = pred_ret * 0.6 + rng.normal(0.0, 0.005, size=n)
    return pd.DataFrame(
        {
            "ticker": ["AAPL"] * n,
            "horizon_type": ["1D"] * n,
            "origin_price": orig,
            "predicted_price": orig * (1.0 + pred_ret),
            "actual_price": orig * (1.0 + real_ret),
        }
    )


class TestCalibrationHardening:
    """Verify non-bool Real/finite guards across conformal calibration functions."""

    def test_winkler_and_conformal_reject_bool_and_invalid_confidence(self) -> None:
        with pytest.raises(ValueError, match="Alpha"):
            calculate_winkler_score(95.0, 105.0, 100.0, alpha=True)
        with pytest.raises(ValueError, match="Alpha"):
            calculate_winkler_score(95.0, 105.0, 100.0, alpha="0.2")  # type: ignore[arg-type]

        residuals = np.array([0.01, -0.02, 0.015, -0.01, 0.025, 0.005])
        with pytest.raises(ValueError, match="confidence_level"):
            compute_conformal_quantile(residuals, confidence_level=float("nan"))
        with pytest.raises(ValueError, match="confidence_level"):
            compute_conformal_quantile(residuals, confidence_level=True)
        with pytest.raises(ValueError, match="confidence_level"):
            compute_conformal_quantile(residuals, confidence_level=1.0)

        with pytest.raises(ValueError, match="origin_price"):
            compute_conformal_prediction_interval(True, 0.01, residuals)
        with pytest.raises(ValueError, match="expected_return"):
            compute_conformal_prediction_interval(100.0, False, residuals)
        with pytest.raises(ValueError, match="confidence_level"):
            compute_conformal_prediction_interval(100.0, 0.01, residuals, confidence_level=True)

    def test_evaluate_interval_calibration_rejects_bool_and_nan(self) -> None:
        df = _sample_calibration_df()
        with pytest.raises(ValueError, match="confidence_level"):
            evaluate_interval_calibration(df, confidence_level=True)
        with pytest.raises(ValueError, match="confidence_level"):
            evaluate_interval_calibration(df, confidence_level=float("nan"))
        receipt = evaluate_interval_calibration(df, confidence_level=0.80)
        assert receipt.sample_size == 12
        assert receipt.empirical_coverage_pct == 100.0


class TestDriftHardening:
    """Verify non-bool Integral window guard and DatetimeIndex chronological sorting."""

    def test_ic_drift_rejects_bool_and_float_window(self) -> None:
        df = _sample_drift_df()
        with pytest.raises(ValueError, match="window"):
            calculate_information_coefficient_drift(df, window=True)
        with pytest.raises(ValueError, match="window"):
            calculate_information_coefficient_drift(df, window=5.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="window"):
            calculate_information_coefficient_drift(df, window=0)

    def test_ic_drift_sorts_reversed_datetime_index_chronologically(self) -> None:
        df = _sample_drift_df(25)
        dates = pd.bdate_range("2025-01-02", periods=25)
        df_asc = df.copy()
        df_asc.index = dates
        df_desc = df_asc.iloc[::-1].copy()

        r_asc = calculate_information_coefficient_drift(df_asc, window=10)
        r_desc = calculate_information_coefficient_drift(df_desc, window=10)
        assert r_asc.trailing_rank_ic == r_desc.trailing_rank_ic
        assert r_asc.mean_rank_ic == r_desc.mean_rank_ic
