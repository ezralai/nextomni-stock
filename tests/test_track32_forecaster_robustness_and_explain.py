"""Track 32 regression tests for Linear & GB ndarray polymorphism, non-finite guards, and vectorized explain."""

import math
import numpy as np
import pytest

from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_forecasters_handle_ndarray_and_non_finite_features_and_targets(cls):
    rng = np.random.default_rng(32)
    X = rng.normal(0.0, 1.0, size=(60, 5))
    p_orig = np.full(60, 100.0)
    y_target = p_orig * (1.0 + 0.01 * X[:, 0] - 0.005 * X[:, 1] + rng.normal(0.0, 0.005, 60))

    # Inject NaN / inf into X and target
    X_dirty = X.copy()
    X_dirty[2, 0] = np.nan
    X_dirty[4, 2] = np.inf
    X_dirty[6, 3] = -np.inf
    y_dirty = y_target.copy()
    y_dirty[5] = np.nan

    model = cls()
    model.fit(X_dirty, y_dirty, p_orig)
    assert model.is_fitted
    assert model.feature_names == ["f0", "f1", "f2", "f3", "f4"]

    X_test = np.array([[0.5, -0.3, np.nan, np.inf, 0.1]])
    pred = model.predict(X_test, np.array([100.0]))
    assert np.all(np.isfinite(pred)) and pred[0] >= 0.01

    p, low, up = model.predict_interval(X_test, np.array([100.0]), confidence_level=0.80)
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(low)) and np.all(np.isfinite(up))
    assert low[0] >= 0.01 and low[0] <= p[0] <= up[0]

    # Additive explain_forecast conservation check
    attrs = model.explain_forecast(X_test)
    assert "intercept" in attrs
    assert all(math.isfinite(v) for v in attrs.values())
    pred_ret = (pred[0] - 100.0) / 100.0
    assert sum(attrs.values()) == pytest.approx(pred_ret, abs=1e-4)
