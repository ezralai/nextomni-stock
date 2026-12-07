"""Regression tests for Track 14: Physical Non-Negativity & Confidence Bounds on
LinearRegressionForecaster / GradientBoostingForecaster and Unified Exchange Calendar Cache.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.session_status import ExchangeSessionEngine, get_exchange_calendar
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_forecaster_predict_interval_enforces_physical_bounds_and_confidence(cls) -> None:
    """Verify lower_price >= 0.01 even under extreme volatility and confidence_level in (0, 1)."""
    rng = np.random.default_rng(7)
    n = 40
    X = pd.DataFrame({"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)})
    p = pd.Series(np.full(n, 10.0))
    y = p * (1.0 + rng.normal(0.0, 0.02, n))

    model = cls().fit(X, y, p, fit_quantiles=False)
    # Simulate extreme volatility where z * residual_std_ > 1.0
    model.residual_std_ = 2.0

    pred, low, up = model.predict_interval(X.iloc[-3:], p_origin=10.0, confidence_level=0.95)
    assert np.all(np.isfinite(pred))
    assert np.all(np.isfinite(low))
    assert np.all(np.isfinite(up))
    assert np.all(low >= 0.01)
    assert np.all(low <= pred)
    assert np.all(pred <= up)

    with pytest.raises(ValueError, match="confidence_level"):
        model.predict_interval(X.iloc[-1:], p_origin=10.0, confidence_level=1.0)
    with pytest.raises(ValueError, match="confidence_level"):
        model.predict_interval(X.iloc[-1:], p_origin=10.0, confidence_level=0.0)


def test_exchange_session_engine_shares_unified_calendar_cache() -> None:
    """Verify ExchangeSessionEngine.get_calendar delegates to shared get_exchange_calendar."""
    assert ExchangeSessionEngine.get_calendar("XNYS") is get_exchange_calendar("XNYS")
