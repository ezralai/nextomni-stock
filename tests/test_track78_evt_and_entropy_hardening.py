"""Track 78 regression tests for EVT and Market Entropy hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.entropy import (
    calculate_permutation_entropy,
    calculate_sample_entropy,
    evaluate_market_entropy_profile,
)
from src.analytics.evt import (
    calculate_evt_var_cvar,
    evaluate_evt_tail_profile,
    fit_generalized_pareto,
)


def test_evt_handles_constant_series_inf_values_and_validates_bounds(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track78-test-secret-key-0123456789")

    # Constant price series must produce finite Cornish-Fisher VaR (no NaN skew/kurt)
    flat_prices = pd.Series([100.0] * 50)
    flat_rec = evaluate_evt_tail_profile("FLAT", flat_prices)
    assert math.isfinite(flat_rec.cornish_fisher_var_99_pct)
    assert math.isfinite(flat_rec.var_99_pct)
    assert flat_rec.verify_integrity() is True

    # Excesses and losses with +/-inf and NaN must remain finite
    xi, beta = fit_generalized_pareto(np.array([0.5, 1.2, np.inf, 2.3, 0.8, 1.5, np.nan, 3.0]))
    assert math.isfinite(xi) and math.isfinite(beta) and beta > 0

    losses = np.concatenate([np.linspace(0.1, 3.0, 40), [np.nan, np.inf, -np.inf]])
    res = calculate_evt_var_cvar(losses, quantile_threshold=0.90, alpha=0.99)
    assert all(math.isfinite(v) for v in res.values())

    for bad_q in (True, 0.0, 1.0, -0.2, float("nan")):
        with pytest.raises(ValueError, match="quantile_threshold"):
            calculate_evt_var_cvar(losses, quantile_threshold=bad_q)  # type: ignore[arg-type]
    for bad_a in (True, 0.0, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            calculate_evt_var_cvar(losses, alpha=bad_a)  # type: ignore[arg-type]


def test_entropy_filters_inf_and_validates_parameters(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track78-test-secret-key-0123456789")

    for bad_tau in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="tau"):
            calculate_permutation_entropy([1.0, 2.0, 3.0, 4.0, 5.0], m=3, tau=bad_tau)  # type: ignore[arg-type]

    for bad_r in (True, 0.0, -0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="r_factor"):
            calculate_sample_entropy(np.linspace(1.0, 20.0, 30), m=2, r_factor=bad_r)  # type: ignore[arg-type]

    for bad_w in (True, 0, 1, -5, 10.5):
        with pytest.raises(ValueError, match="window"):
            evaluate_market_entropy_profile("AAPL", np.linspace(100.0, 120.0, 40), window=bad_w)  # type: ignore[arg-type]

    # Prices with +/-inf must be stripped cleanly before computing history
    prices = pd.Series(np.linspace(100.0, 140.0, 45))
    prices.iloc[10] = np.inf
    prices.iloc[20] = -np.inf
    rec = evaluate_market_entropy_profile("AAPL", prices, window=30, m=3)
    assert math.isfinite(rec.permutation_entropy)
    assert all(math.isfinite(r["price"]) for r in rec.entropy_history)
    assert rec.verify_integrity() is True
