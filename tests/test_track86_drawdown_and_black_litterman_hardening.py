"""Track 86 regression tests for Black-Litterman production integration fixes and Drawdown Analytics hardening."""

import math
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from src.analytics.black_litterman import evaluate_black_litterman_portfolio
from src.analytics.drawdown_analytics import compute_drawdown_metrics, evaluate_drawdown_profile


def test_black_litterman_rmt_denoising_actually_executes_and_validates_params(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track86-test-secret-key-0123456789")
    rng = np.random.default_rng(86)
    dates = pd.date_range("2025-01-02", periods=90, freq="B")
    sample_returns = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0005, 0.015, 90),
            "MSFT": rng.normal(0.0004, 0.014, 90),
            "NVDA": rng.normal(0.0008, 0.025, 90),
        },
        index=dates,
    )

    with patch("src.analytics.black_litterman.build_aligned_returns_matrix", return_value=sample_returns) as mock_build:
        rec = evaluate_black_litterman_portfolio(
            universe=["AAPL", "MSFT", "NVDA"],
            views_dict={"NVDA": 0.25},
            lookback_window=60,
            denoise_cov=True,
            market_weights={"AAPL": 0.0, "MSFT": 0.0, "NVDA": 0.0},
        )
        # Verify canonical min_sessions kwarg (not invalid lookback_window kwarg)
        _, kwargs = mock_build.call_args
        assert "min_sessions" in kwargs
        assert "lookback_window" not in kwargs

    assert rec.is_rmt_denoised is True
    assert rec.sample_sessions == 60
    assert rec.verify_integrity() is True

    with pytest.raises(ValueError, match="tau"):
        evaluate_black_litterman_portfolio(["AAPL", "MSFT"], tau=0.0)
    with pytest.raises(ValueError, match="risk_aversion_delta"):
        evaluate_black_litterman_portfolio(["AAPL", "MSFT"], risk_aversion_delta=-1.0)
    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_black_litterman_portfolio(["AAPL", "MSFT"], lookback_window=30.5)  # type: ignore[arg-type]


def test_drawdown_analytics_sanitizes_inf_zero_prices_and_validates_finite_returns(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track86-test-secret-key-0123456789")

    with pytest.raises(ValueError, match="annualized_return"):
        compute_drawdown_metrics(np.array([1.0, 1.1, 1.05, 1.2, 1.15]), annualized_return=float("nan"))

    rng = np.random.default_rng(86)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, 40))))
    prices.iloc[5] = np.inf
    prices.iloc[12] = 0.0

    rec = evaluate_drawdown_profile("AAPL", prices)
    assert math.isfinite(rec.pain_index_pct)
    assert math.isfinite(rec.burke_ratio)
    assert math.isfinite(rec.ulcer_performance_index)
    assert rec.verify_integrity() is True
