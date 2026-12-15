"""Track 49 regression tests: RegimeAdaptiveForecaster validation, scalar broadcast, and floors."""

import numpy as np
import pandas as pd
import pytest

from src.models.adaptive_ensemble import RegimeAdaptiveForecaster


def _make_regime_data(n: int = 60):
    rng = np.random.default_rng(49)
    X = pd.DataFrame(
        {
            "price_to_sma_20": rng.uniform(0.95, 1.05, size=n),
            "vol_regime_ratio": rng.uniform(0.8, 1.4, size=n),
            "lag_return_1": rng.normal(0.0, 0.015, size=n),
        }
    )
    p_origin = 100.0 + np.cumsum(rng.normal(0.02, 0.5, size=n))
    y_target = p_origin * (1.0 + 0.2 * X["lag_return_1"].to_numpy() + rng.normal(0.0, 0.005, size=n))
    return X, y_target, p_origin


def test_partial_regime_weights_merge_with_defaults_and_validate() -> None:
    """Partial regime_weights dict must merge with DEFAULT_REGIME_WEIGHTS and normalize/validate."""
    model = RegimeAdaptiveForecaster(regime_weights={"BULL_TREND": (1.0, 3.0)})
    assert model.get_regime_weights("BULL_TREND") == pytest.approx((0.25, 0.75))
    assert model.get_regime_weights("DEFAULT") == pytest.approx((0.50, 0.50))

    with pytest.raises(ValueError, match="must be finite"):
        RegimeAdaptiveForecaster(regime_weights={"PANIC_CRISIS": (-0.1, 1.1)})
    with pytest.raises(ValueError, match="must be finite"):
        RegimeAdaptiveForecaster(regime_weights={"PANIC_CRISIS": (0.0, 0.0)})
    with pytest.raises(ValueError, match="must be finite"):
        RegimeAdaptiveForecaster(regime_weights={"PANIC_CRISIS": (float("nan"), 0.5)})


def test_adaptive_fit_handles_scalar_origin_corrupt_rows_and_unfitted_guard() -> None:
    """Scalar p_origin broadcasts cleanly, corrupt rows filter out, and unfitted importances fail."""
    unfitted = RegimeAdaptiveForecaster()
    with pytest.raises(RuntimeError, match="must be fitted"):
        unfitted.get_feature_importances()

    X, y, p = _make_regime_data(60)
    with pytest.raises(ValueError, match="Mismatched lengths"):
        unfitted.fit(X, y[:-1], p)
    with pytest.raises(ValueError, match="No valid finite"):
        unfitted.fit(X, np.full(60, np.nan), p)

    # Scalar p_origin + corrupt rows
    y_dirty = y.copy()
    y_dirty[2] = np.nan
    y_dirty[5] = np.inf
    model = RegimeAdaptiveForecaster()
    model.fit(X, y_dirty, p_origin=100.0, fit_quantiles=False)

    preds = model.predict(X.iloc[-5:], 100.0)
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.01)

    imps = model.get_feature_importances()
    assert {"price_to_sma_20", "vol_regime_ratio", "lag_return_1"}.issubset(imps.keys())
