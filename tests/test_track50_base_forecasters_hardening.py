"""Track 50 regression tests: Linear & GB forecaster non-positive origin filtering and hyperparameter bounds."""

import numpy as np
import pandas as pd
import pytest

from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster


def _make_base_data(n: int = 50):
    rng = np.random.default_rng(50)
    X = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(0.0, 1.0, size=n),
        }
    )
    p = np.full(n, 100.0)
    y = p * (1.0 + 0.01 * X["f1"].to_numpy() + rng.normal(0.0, 0.002, size=n))
    return X, y, p


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_non_positive_p_origin_filtered_without_1e8_return_explosion(cls) -> None:
    """Zero or negative p_origin rows must be dropped, not divided by 1e-6 into 1e8 returns."""
    X, y, p = _make_base_data(50)
    p_corrupt = p.copy()
    p_corrupt[0] = 0.0
    p_corrupt[1] = -25.0

    model = cls()
    model.fit(X, y, p_corrupt)
    preds = model.predict(X.iloc[-5:], 100.0)
    assert np.all(np.isfinite(preds))
    # Predictions must remain near 100, NOT exploded by a 1e8 return outlier
    assert np.all((preds > 80.0) & (preds < 120.0))


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_base_forecasters_reject_empty_mismatched_and_all_invalid_origins(cls) -> None:
    """Empty X, mismatched lengths, and all non-positive p_origin raise ValueError."""
    X, y, p = _make_base_data(20)
    model = cls()

    with pytest.raises(ValueError, match="empty dataset"):
        model.fit(X.iloc[:0], y[:0], p[:0])
    with pytest.raises(ValueError, match="Mismatched lengths"):
        model.fit(X, y[:-1], p)
    with pytest.raises(ValueError, match="positive p_origin"):
        model.fit(X, y, np.zeros_like(p))


def test_base_forecaster_hyperparameter_validation() -> None:
    """Invalid Ridge alpha or HistGB tree/regularization hyperparameters raise ValueError."""
    with pytest.raises(ValueError, match="alpha must be finite and >= 0"):
        LinearRegressionForecaster(alpha=-1.0)
    with pytest.raises(ValueError, match="alpha must be finite and >= 0"):
        LinearRegressionForecaster(alpha=float("nan"))

    with pytest.raises(ValueError, match="max_depth must be >= 1"):
        GradientBoostingForecaster(max_depth=0)
    with pytest.raises(ValueError, match="min_samples_leaf must be >= 1"):
        GradientBoostingForecaster(min_samples_leaf=0)
    with pytest.raises(ValueError, match="l2_regularization must be finite and >= 0"):
        GradientBoostingForecaster(l2_regularization=-0.5)
    with pytest.raises(ValueError, match="max_iter must be >= 1"):
        GradientBoostingForecaster(max_iter=0)
