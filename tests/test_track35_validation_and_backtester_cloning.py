"""Track 35 regression tests for WalkForwardValidator bounds and Backtester forecaster cloning."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.backtester import _clone_forecaster, run_forecast_backtest
from src.evaluation.validation import WalkForwardValidator
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.stacking import StackingForecaster


def _sample_obs_df(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(35)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, n)))
    return pd.DataFrame(
        {
            "session_date": dates,
            "open": prices * 0.998,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "close": prices,
            "adj_close": prices,
            "volume": rng.integers(500_000, 1_500_000, size=n).astype(float),
        }
    )


def test_walk_forward_validator_bounds_and_missing_metadata_columns():
    with pytest.raises(ValueError, match="min_train_sessions"):
        WalkForwardValidator(min_train_sessions=5)
    with pytest.raises(ValueError, match="step_size"):
        WalkForwardValidator(min_train_sessions=30, step_size=0)

    df = _sample_obs_df(160)
    validator = WalkForwardValidator(min_train_sessions=100, step_size=5)
    with pytest.raises(ValueError, match="horizon_sessions"):
        validator.evaluate(df, horizon_sessions=0)

    # Works cleanly even without 'ticker' or 'exchange' columns
    res = validator.evaluate(df, horizon_sessions=5, alpha=2.0)
    assert res["ticker"] == "UNKNOWN"
    assert res["exchange"] == "UNKNOWN"
    assert res["walk_forward_steps"] > 0


def test_backtester_bounds_and_clone_forecaster_preserves_hyperparameters():
    df = _sample_obs_df(160)
    with pytest.raises(ValueError, match="horizon_sessions"):
        run_forecast_backtest(df, horizon_sessions=0)
    with pytest.raises(ValueError, match="fee_bps"):
        run_forecast_backtest(df, fee_bps=-1.0)
    with pytest.raises(ValueError, match="target_annual_vol"):
        run_forecast_backtest(df, target_annual_vol=0.0)
    with pytest.raises(ValueError, match="max_leverage"):
        run_forecast_backtest(df, max_leverage=-0.5)

    lin = LinearRegressionForecaster(alpha=25.0)
    gb = GradientBoostingForecaster(max_depth=5, min_samples_leaf=7, l2_regularization=3.5, max_iter=25)
    stack = StackingForecaster(linear_forecaster=lin, gb_forecaster=gb, n_splits=4, purge_gap=2)
    ens = ConvexEnsembleForecaster(linear_forecaster=lin, gb_forecaster=gb, n_splits=4, purge_gap=1)
    adapt = RegimeAdaptiveForecaster(
        linear_forecaster=lin,
        gb_forecaster=gb,
        regime_weights={"BULL_TREND": (0.2, 0.8), "DEFAULT": (0.5, 0.5)},
    )

    c_stack = _clone_forecaster(stack, purge_gap=4)
    assert isinstance(c_stack, StackingForecaster)
    assert c_stack.linear_model.alpha == 25.0
    assert c_stack.gb_model.max_depth == 5
    assert c_stack.gb_model.max_iter == 25
    assert c_stack.purge_gap == 4

    c_ens = _clone_forecaster(ens, purge_gap=4)
    assert isinstance(c_ens, ConvexEnsembleForecaster)
    assert c_ens.purge_gap == 4
    assert c_ens.linear_model.alpha == 25.0

    c_adapt = _clone_forecaster(adapt, purge_gap=4)
    assert isinstance(c_adapt, RegimeAdaptiveForecaster)
    assert c_adapt.regime_weights["BULL_TREND"] == (0.2, 0.8)
    assert c_adapt.gb_model.l2_regularization == 3.5
