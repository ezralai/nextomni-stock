"""Track 64 regression tests: Backtester parameter bounds, drawdown NaN filtering, cloning, and bankruptcy floor."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.backtester import (
    _clone_forecaster,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    run_forecast_backtest,
)
from src.models.stacking import StackingForecaster


def test_ratio_and_drawdown_helpers_validate_periods_and_filter_non_finite() -> None:
    """Sharpe/Sortino reject periods_per_year < 1; max_drawdown filters NaN/Inf cleanly."""
    with pytest.raises(ValueError, match="periods_per_year must be >= 1"):
        calculate_sharpe_ratio([0.01, -0.01, 0.02], periods_per_year=0)
    with pytest.raises(ValueError, match="periods_per_year must be >= 1"):
        calculate_sortino_ratio([0.01, -0.01, 0.02], periods_per_year=0)

    dd = calculate_max_drawdown([100.0, np.nan, 120.0, np.inf, 90.0])
    assert math.isfinite(dd)
    assert dd == pytest.approx(25.0)


def test_backtester_validates_nan_params_and_clones_stacking_min_fold_size() -> None:
    """NaN fee/vol/leverage/threshold and min_train < 10 raise ValueError; Stacking clone keeps min_fold_size."""
    df = pd.DataFrame({"session_date": ["2025-01-01"], "adj_close": [100.0], "volume": [1000.0]})

    with pytest.raises(ValueError, match="min_train_sessions must be >= 10"):
        run_forecast_backtest(df, min_train_sessions=5)
    with pytest.raises(ValueError, match="fee_bps must be finite"):
        run_forecast_backtest(df, fee_bps=float("nan"))
    with pytest.raises(ValueError, match="target_annual_vol must be finite"):
        run_forecast_backtest(df, target_annual_vol=float("nan"))
    with pytest.raises(ValueError, match="max_leverage must be finite"):
        run_forecast_backtest(df, max_leverage=float("nan"))
    with pytest.raises(ValueError, match="threshold_return_bps must be finite"):
        run_forecast_backtest(df, threshold_return_bps=float("nan"))

    parent = StackingForecaster(n_splits=3, min_fold_size=18, purge_gap=2)
    cloned = _clone_forecaster(parent, purge_gap=4)
    assert isinstance(cloned, StackingForecaster)
    assert cloned.n_splits == 3
    assert cloned.min_fold_size == 18
    assert cloned.purge_gap == 4
