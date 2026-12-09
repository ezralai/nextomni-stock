"""Track 18 regression tests for probability, risk, and portfolio numerical guards."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.portfolio import compute_ledoit_wolf_covariance, optimize_alpha_portfolio
from src.analytics.probability import calculate_directional_probability
from src.analytics.risk import (
    calculate_cdar,
    calculate_cvar_historical,
    calculate_dar,
    calculate_var_cornish_fisher,
    calculate_var_gaussian,
    calculate_var_historical,
    compute_multi_horizon_risk_profile,
    simulate_macro_stress_scenarios,
)
from src.analytics.screener import ScreenerRecord


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), float("-inf")])
def test_directional_probability_non_finite_return_is_neutral(bad_return: float):
    prob, conviction = calculate_directional_probability(bad_return, 0.02)
    assert prob == 0.5
    assert conviction == "NEUTRAL"


@pytest.mark.parametrize("bad_conf", [0.0, 1.0, -0.05, 1.5, float("nan")])
def test_risk_metrics_reject_invalid_confidence_level(bad_conf: float):
    sample = np.linspace(-0.03, 0.03, 30)
    dd = np.linspace(0.0, 0.15, 30)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_var_gaussian(sample, confidence_level=bad_conf)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_var_cornish_fisher(sample, confidence_level=bad_conf)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_var_historical(sample, confidence_level=bad_conf)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_cvar_historical(sample, confidence_level=bad_conf)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_dar(dd, confidence_level=bad_conf)
    with pytest.raises(ValueError, match="confidence_level"):
        calculate_cdar(dd, confidence_level=bad_conf)


def test_risk_profile_and_stress_handle_flat_zero_and_nan_prices():
    flat_df = pd.DataFrame({"adj_close": [100.0] * 25 + [0.0, -5.0, np.nan]})
    profile = compute_multi_horizon_risk_profile(flat_df, horizons=[1, 5])
    assert "1_SESSION" in profile
    assert math.isfinite(profile["1_SESSION"]["skewness"])
    assert math.isfinite(profile["1_SESSION"]["excess_kurtosis"])

    with pytest.raises(ValueError, match="Horizon must be >= 1"):
        compute_multi_horizon_risk_profile(flat_df, horizons=[0])

    nan_df = pd.DataFrame({"adj_close": [np.nan, 0.0, -1.0, np.nan, 0.0, np.nan]})
    assert simulate_macro_stress_scenarios(nan_df) == []


def test_portfolio_handles_inf_returns_and_short_overlap_fallback():
    rng = np.random.default_rng(42)
    returns_df = pd.DataFrame(
        {
            "AAPL": rng.normal(0.001, 0.015, 20),
            "MSFT": rng.normal(0.001, 0.014, 20),
        }
    )
    returns_df.iloc[3, 0] = np.inf
    returns_df.iloc[7, 1] = -np.inf

    lw = compute_ledoit_wolf_covariance(returns_df)
    assert lw.sample_size == 18
    assert not lw.shrunk_covariance.empty
    assert np.all(np.isfinite(lw.shrunk_covariance.values))

    short_returns = returns_df.iloc[:3].replace([np.inf, -np.inf], 0.0)
    records = [
        ScreenerRecord(
            rank=1,
            ticker="AAPL",
            exchange="XNAS",
            company_name="Apple Inc.",
            currency="USD",
            latest_price=180.0,
            expected_return_pct=2.22,
            directional_win_probability=0.62,
            conviction_label="LEAN BULLISH",
            cornish_fisher_var_pct=2.5,
            predicted_sharpe=1.1,
            horizon_sessions=5,
            model_family="linear",
        ),
        ScreenerRecord(
            rank=2,
            ticker="MSFT",
            exchange="XNAS",
            company_name="Microsoft Corp.",
            currency="USD",
            latest_price=410.0,
            expected_return_pct=1.46,
            directional_win_probability=0.58,
            conviction_label="LEAN BULLISH",
            cornish_fisher_var_pct=2.1,
            predicted_sharpe=0.9,
            horizon_sessions=5,
            model_family="linear",
        ),
    ]
    receipt = optimize_alpha_portfolio(records, returns_df=short_returns, mode="max_sharpe")
    assert receipt.mode == "equal_weight"
    assert sum(receipt.weights.values()) == pytest.approx(1.0, abs=1e-4)
