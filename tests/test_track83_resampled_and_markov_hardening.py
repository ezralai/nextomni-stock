"""Track 83 regression tests for Resampled Portfolio and Markov Regime hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.markov_regime import (
    evaluate_markov_regime_profile,
    fit_two_state_markov_switching,
)
from src.analytics.resampled_portfolio import compute_resampled_efficient_frontier


def test_resampled_frontier_sanitizes_inf_nan_and_validates_integer_params(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track83-test-secret-key-0123456789")
    rng = np.random.default_rng(83)
    df = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0005, 0.015, 40),
            "MSFT": rng.normal(0.0004, 0.014, 40),
        }
    )
    df.loc[5, "AAPL"] = np.inf
    df.loc[10, "MSFT"] = np.nan

    rec = compute_resampled_efficient_frontier(
        df, num_simulations=20, num_frontier_points=5, random_state=42
    )
    assert math.isfinite(rec.resampled_max_sharpe.sharpe_ratio)
    assert rec.verify_integrity() is True

    for bad_sim in (True, 0, -5, 25.5):
        with pytest.raises(ValueError, match="num_simulations"):
            compute_resampled_efficient_frontier(df, num_simulations=bad_sim)  # type: ignore[arg-type]
    for bad_pts in (True, 1, 5.5):
        with pytest.raises(ValueError, match="num_frontier_points"):
            compute_resampled_efficient_frontier(df, num_frontier_points=bad_pts)  # type: ignore[arg-type]


def test_markov_regime_handles_inf_zero_prices_and_validates_params(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track83-test-secret-key-0123456789")
    rng = np.random.default_rng(83)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 70))))
    prices.iloc[10] = np.inf
    prices.iloc[20] = 0.0

    rec = evaluate_markov_regime_profile("AAPL", prices, window=60)
    assert math.isfinite(rec.log_likelihood)
    assert 0.0 <= rec.current_crisis_probability <= 1.0
    assert rec.verify_integrity() is True

    for bad_iter in (True, 0, -1, 5.5):
        with pytest.raises(ValueError, match="max_iter"):
            fit_two_state_markov_switching(np.zeros(40), max_iter=bad_iter)  # type: ignore[arg-type]
    for bad_tol in (True, -1e-4, float("nan")):
        with pytest.raises(ValueError, match="tol"):
            fit_two_state_markov_switching(np.zeros(40), tol=bad_tol)  # type: ignore[arg-type]
    for bad_win in (True, 0, -10, 60.5):
        with pytest.raises(ValueError, match="window"):
            evaluate_markov_regime_profile("AAPL", prices, window=bad_win)  # type: ignore[arg-type]
