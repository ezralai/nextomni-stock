"""Track 79 regression tests for GARCH and Factor Attribution hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.factor_attribution import (
    construct_style_factor_returns,
    estimate_factor_betas,
    evaluate_factor_attribution,
)
from src.analytics.garch import (
    evaluate_garch_profile,
    fit_gjr_garch,
    forecast_garch_term_structure,
)


def test_garch_sanitizes_inf_zero_prices_and_validates_horizons(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track79-test-secret-key-0123456789")

    # Empty/all-NaN returns must not emit RuntimeWarning or NaN params
    empty_fit = fit_gjr_garch(np.array([np.nan, np.inf]))
    assert math.isfinite(empty_fit["omega"]) and empty_fit["omega"] > 0

    for bad_h in ([], [0], [-1], [True], [1.5]):
        with pytest.raises(ValueError, match="horizon"):
            forecast_garch_term_structure(empty_fit, horizons=bad_h)  # type: ignore[arg-type]

    rng = np.random.default_rng(79)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 60))))
    prices.iloc[10] = np.inf
    prices.iloc[20] = 0.0
    rec = evaluate_garch_profile("AAPL", prices)
    assert math.isfinite(rec.current_conditional_volatility_ann_pct)
    assert math.isfinite(rec.unconditional_volatility_ann_pct)
    assert rec.verify_integrity() is True


def test_factor_attribution_accepts_dataframe_from_get_all_stocks(monkeypatch):
    """Regression test: real db.get_all_stocks() returns a DataFrame, not list[dict]."""
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track79-test-secret-key-0123456789")
    rng = np.random.default_rng(79)
    dates = pd.date_range("2025-01-01", periods=70, freq="B")
    mock_returns = pd.DataFrame(
        {
            "JPM": rng.normal(0.0004, 0.014, 70),
            "BAC": rng.normal(0.0003, 0.015, 70),
            "WFC": rng.normal(0.0002, 0.013, 70),
        },
        index=dates,
    )
    stocks_df = pd.DataFrame(
        [
            {"ticker": "JPM", "exchange": "XNYS"},
            {"ticker": "BAC", "exchange": "XNYS"},
            {"ticker": "WFC", "exchange": "XNYS"},
        ]
    )
    monkeypatch.setattr("src.analytics.factor_attribution.get_all_stocks", lambda db_path=None: stocks_df)
    monkeypatch.setattr(
        "src.analytics.factor_attribution.build_aligned_returns_matrix",
        lambda tickers, exchange, db_path=None, min_sessions=60: mock_returns,
    )

    rec = evaluate_factor_attribution("JPM", exchange="XNYS", min_sessions=30)
    assert rec.sample_sessions > 0
    assert "MKT" in rec.factor_betas
    assert rec.verify_integrity() is True


def test_factor_attribution_validates_windows_and_max_lags():
    df = pd.DataFrame({"A": [0.01] * 30, "B": [-0.01] * 30})
    with pytest.raises(ValueError, match="window_vol"):
        construct_style_factor_returns(df, window_vol=1)
    with pytest.raises(ValueError, match="window_mom"):
        construct_style_factor_returns(df, window_mom=True)  # type: ignore[arg-type]

    for bad_lag in (True, -1, 2.5):
        with pytest.raises(ValueError, match="max_lags"):
            estimate_factor_betas(df["A"], df[["B"]], max_lags=bad_lag)  # type: ignore[arg-type]
