"""Track 65 regression tests: Screener bounds/resilience & Risk chronological ordering."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.risk import (
    compute_multi_horizon_risk_profile,
    simulate_macro_stress_scenarios,
)
from src.analytics.screener import screen_asset_universe


def test_risk_profile_and_stress_scenarios_sort_chronologically_and_validate_position() -> None:
    """Unsorted DataFrames produce identical VaR/CVaR/stress results to chronologically sorted DataFrames."""
    rng = np.random.default_rng(65)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=n)))
    df_sorted = pd.DataFrame({"session_date": dates, "adj_close": prices})
    df_reversed = df_sorted.iloc[::-1].reset_index(drop=True)

    prof_sorted = compute_multi_horizon_risk_profile(df_sorted, horizons=[1, 5])
    prof_reversed = compute_multi_horizon_risk_profile(df_reversed, horizons=[1, 5])
    assert prof_sorted == prof_reversed

    stress_sorted = simulate_macro_stress_scenarios(df_sorted, position_value=10000.0)
    stress_reversed = simulate_macro_stress_scenarios(df_reversed, position_value=10000.0)
    assert stress_sorted == stress_reversed

    with pytest.raises(ValueError, match="position_value must be finite"):
        simulate_macro_stress_scenarios(df_sorted, position_value=float("nan"))
    with pytest.raises(ValueError, match="position_value must be finite"):
        simulate_macro_stress_scenarios(df_sorted, position_value=-100.0)


def test_screener_validates_min_observations_and_skips_short_corrupt_asset(monkeypatch) -> None:
    """min_observations < 1 raises ValueError; an asset failing build_feature_matrix is skipped cleanly."""
    with pytest.raises(ValueError, match="min_observations must be >= 1"):
        screen_asset_universe(min_observations=0)

    monkeypatch.setattr(
        "src.analytics.screener.get_all_stocks",
        lambda exchange=None, db_path=None: pd.DataFrame(
            [{"ticker": "JPM", "exchange": "XNYS", "company_name": "JPM", "currency": "USD"}]
        ),
    )
    # 10 rows passes min_observations=5 but fails build_feature_matrix (< 25) -> must skip cleanly, not crash
    short_obs = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-01", periods=10, freq="B").strftime("%Y-%m-%d"),
            "adj_close": [100.0 + i for i in range(10)],
            "volume": [1000.0] * 10,
        }
    )
    monkeypatch.setattr("src.analytics.screener.get_observations", lambda ticker, db_path=None: short_obs)
    assert screen_asset_universe(min_observations=5) == []
