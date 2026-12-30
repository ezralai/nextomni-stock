"""Track 84 regression tests for Jump Diffusion and Downside Risk hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.downside_risk import (
    compute_downside_and_upside_beta,
    compute_realized_semivariance,
    evaluate_downside_risk_profile,
)
from src.analytics.jump_diffusion import (
    compute_bipower_variation,
    compute_bns_jump_test_statistic,
    compute_realized_variance,
    compute_tripower_quarticity,
    evaluate_jump_diffusion_profile,
)


def test_jump_diffusion_sanitizes_inf_zero_prices_and_validates_window(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track84-test-secret-key-0123456789")

    rets = np.array([0.01, -0.02, np.nan, np.inf, 0.015, -0.005])
    assert math.isfinite(compute_realized_variance(rets))
    assert math.isfinite(compute_bipower_variation(rets))
    assert math.isfinite(compute_tripower_quarticity(rets))
    assert compute_bns_jump_test_statistic(float("nan"), 0.01, 0.001, 20) == (0.0, 1.0, False)

    rng = np.random.default_rng(84)
    prices = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 40))))
    prices.iloc[5] = np.inf
    prices.iloc[12] = 0.0

    rec = evaluate_jump_diffusion_profile("AAPL", prices, window=21)
    assert math.isfinite(rec.bns_z_statistic)
    assert 0.0 <= rec.p_value <= 1.0
    assert rec.verify_integrity() is True

    for bad_w in (True, 5, 21.5):
        with pytest.raises(ValueError, match="Observation window must be at least 10 sessions"):
            evaluate_jump_diffusion_profile("AAPL", prices, window=bad_w)  # type: ignore[arg-type]


def test_downside_risk_sanitizes_inf_zero_prices_and_validates_window(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track84-test-secret-key-0123456789")

    rv, rs_p, rs_m, ratio = compute_realized_semivariance([0.01, -0.02, np.inf, np.nan, 0.005])
    assert all(math.isfinite(v) for v in (rv, rs_p, rs_m, ratio))

    rng = np.random.default_rng(84)
    a_ret = rng.normal(0.0, 0.015, 25)
    m_ret = rng.normal(0.0, 0.012, 25)
    a_ret[3] = np.inf
    m_ret[7] = np.nan
    betas = compute_downside_and_upside_beta(a_ret, m_ret)
    assert all(math.isfinite(v) for v in betas)

    dates = pd.date_range("2025-01-02", periods=45, freq="B")
    p_asset = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, 45))), index=dates)
    p_bench = pd.Series(400.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.011, 45))), index=dates)
    p_asset.iloc[4] = np.inf
    p_asset.iloc[10] = 0.0

    rec = evaluate_downside_risk_profile("AAPL", p_asset, benchmark_prices=p_bench, window=25)
    assert math.isfinite(rec.downside_beta)
    assert math.isfinite(rec.upside_beta)
    assert rec.verify_integrity() is True

    for bad_w in (True, 10, 25.5):
        with pytest.raises(ValueError, match="Lookback window must be at least 20 sessions"):
            evaluate_downside_risk_profile("AAPL", p_asset, benchmark_prices=p_bench, window=bad_w)  # type: ignore[arg-type]
