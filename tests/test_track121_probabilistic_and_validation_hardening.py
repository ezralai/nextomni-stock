"""Track 121: Hardening src/evaluation/probabilistic.py & src/evaluation/validation.py."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.probabilistic import (
    calculate_pinball_loss,
    evaluate_probabilistic_forecasts,
)
from src.evaluation.validation import WalkForwardValidator


def _sample_predictions_df(n: int = 10) -> pd.DataFrame:
    actual = np.linspace(100.0, 110.0, n)
    return pd.DataFrame(
        {
            "ticker": ["AAPL"] * n,
            "model_family": ["linear"] * n,
            "horizon_sessions": [1] * n,
            "actual_target_price": actual,
            "predicted_target_price": actual + 0.2,
            "prediction_interval_lower": actual - 2.0,
            "prediction_interval_upper": actual + 2.0,
        }
    )


def _sample_ohlcv(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(121)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n)))
    return pd.DataFrame(
        {
            "session_date": dates.strftime("%Y-%m-%d"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(100_000, 500_000, size=n),
        }
    )


class TestProbabilisticHardening:
    """Verify non-bool Real/Integral guards in probabilistic evaluation."""

    def test_pinball_loss_rejects_bool_and_non_real_quantile(self) -> None:
        y = np.array([100.0, 102.0])
        q = np.array([100.5, 101.5])
        with pytest.raises(ValueError, match="Quantile"):
            calculate_pinball_loss(y, q, quantile=True)
        with pytest.raises(ValueError, match="Quantile"):
            calculate_pinball_loss(y, q, quantile="0.5")  # type: ignore[arg-type]

    def test_evaluate_probabilistic_forecasts_rejects_bool_and_invalid_horizon(self) -> None:
        df = _sample_predictions_df()
        with pytest.raises(ValueError, match="nominal_confidence"):
            evaluate_probabilistic_forecasts(df, nominal_confidence=True)
        with pytest.raises(ValueError, match="nominal_confidence"):
            evaluate_probabilistic_forecasts(df, nominal_confidence="0.8")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="horizon_sessions"):
            evaluate_probabilistic_forecasts(df, horizon_sessions=True)
        with pytest.raises(ValueError, match="horizon_sessions"):
            evaluate_probabilistic_forecasts(df, horizon_sessions=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="horizon_sessions"):
            evaluate_probabilistic_forecasts(df, horizon_sessions=0)

        receipt = evaluate_probabilistic_forecasts(df, horizon_sessions=1, nominal_confidence=0.80)
        assert receipt.sample_size == 10
        assert receipt.horizon_sessions == 1


class TestValidationHardening:
    """Verify non-bool Real/Integral guards in WalkForwardValidator."""

    def test_walk_forward_validator_rejects_non_real_alpha(self) -> None:
        df = _sample_ohlcv()
        validator = WalkForwardValidator(min_train_sessions=60, step_size=10)
        with pytest.raises(ValueError, match="alpha"):
            validator.evaluate(df, horizon_sessions=1, alpha="1.0")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha"):
            validator.evaluate(df, horizon_sessions=1, alpha=True)
        with pytest.raises(ValueError, match="alpha"):
            validator.evaluate(df, horizon_sessions=1, alpha=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="horizon_sessions"):
            validator.evaluate(df, horizon_sessions=True, alpha=1.0)

        res = validator.evaluate(df, horizon_sessions=1, alpha=1.0)
        assert res["walk_forward_steps"] > 0
        assert res["horizon_sessions"] == 1
