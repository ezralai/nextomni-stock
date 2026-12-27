"""Track 66 regression tests: Portfolio optimizer bounds, finite condition numbers, and single-asset safety."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.portfolio import (
    build_aligned_returns_matrix,
    compute_ledoit_wolf_covariance,
    optimize_alpha_portfolio,
)
from src.analytics.screener import ScreenerRecord


def _rec(ticker: str, exp_ret: float = 2.0) -> ScreenerRecord:
    return ScreenerRecord(
        rank=1,
        ticker=ticker,
        exchange="XNYS",
        company_name=ticker,
        currency="USD",
        latest_price=100.0,
        expected_return_pct=exp_ret,
        directional_win_probability=0.6,
        conviction_label="MODERATE BULLISH",
        cornish_fisher_var_pct=3.0,
        predicted_sharpe=1.2,
        horizon_sessions=5,
        model_family="linear",
    )


def test_ledoit_wolf_caps_singular_infinite_condition_numbers() -> None:
    """Collinear / constant return columns must yield strictly finite condition numbers."""
    n = 40
    base = np.linspace(-0.02, 0.02, n)
    df = pd.DataFrame({"A": base, "B": base * 2.0, "C": np.zeros(n)})
    receipt = compute_ledoit_wolf_covariance(df)
    assert math.isfinite(receipt.sample_condition_number)
    assert math.isfinite(receipt.shrunk_condition_number)


def test_portfolio_validates_bounds_and_handles_corrupt_single_asset(monkeypatch) -> None:
    """Reject invalid max_weight/risk_free_rate/min_sessions; single-asset handles NaN/Inf prices cleanly."""
    with pytest.raises(ValueError, match="min_sessions must be >= 2"):
        build_aligned_returns_matrix(["JPM"], min_sessions=1)

    recs = [_rec("JPM")]
    with pytest.raises(ValueError, match="max_weight must be finite"):
        optimize_alpha_portfolio(recs, max_weight=0.0)
    with pytest.raises(ValueError, match="max_weight must be finite"):
        optimize_alpha_portfolio(recs, max_weight=1.5)
    with pytest.raises(ValueError, match="max_weight must be finite"):
        optimize_alpha_portfolio(recs, max_weight=float("nan"))
    with pytest.raises(ValueError, match="risk_free_rate must be finite"):
        optimize_alpha_portfolio(recs, risk_free_rate=float("nan"))

    # Single asset with unsorted + inf rows stays strictly finite
    bad_obs = pd.DataFrame(
        {
            "session_date": pd.date_range("2025-01-01", periods=15, freq="B").strftime("%Y-%m-%d")[::-1],
            "adj_close": [100.0] * 14 + [np.inf],
        }
    )
    monkeypatch.setattr("src.analytics.portfolio.get_observations", lambda ticker, db_path=None: bad_obs)
    receipt = optimize_alpha_portfolio(recs, mode="max_sharpe", max_weight=0.5)
    assert math.isfinite(receipt.annualized_volatility_pct)
    assert math.isfinite(receipt.sharpe_ratio)
    assert math.isfinite(receipt.cvar_95_pct)
