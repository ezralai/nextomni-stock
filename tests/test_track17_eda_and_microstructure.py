"""Regression tests for Track 17: EDA Path-Traversal/XSS & Numerical Finiteness Hardening
and Microstructure +/-inf Return Sanitization.
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.analytics.eda import compute_stock_analytics, export_eda_report
from src.features.microstructure import compute_amihud_illiquidity, compute_kyle_lambda_proxy
from src.security.validators import SecurityValidationError


def test_eda_constant_series_produces_finite_moments() -> None:
    """Verify compute_stock_analytics returns finite skewness/kurtosis/vol on flat prices."""
    n = 30
    df = pd.DataFrame(
        {
            "ticker": ["FLAT"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d"),
            "adj_close": [100.0] * n,
            "volume": [100_000] * n,
        }
    )
    _, stats = compute_stock_analytics(df)
    assert math.isfinite(stats.skewness) and stats.skewness == 0.0
    assert math.isfinite(stats.kurtosis) and stats.kurtosis == 0.0
    assert math.isfinite(stats.annualized_volatility_pct) and stats.annualized_volatility_pct == 0.0
    assert math.isfinite(stats.max_drawdown_pct) and stats.max_drawdown_pct == 0.0


def test_export_eda_report_rejects_traversal_ticker(tmp_path: Path) -> None:
    """Verify export_eda_report validates ticker against allowlist before touching disk."""
    with pytest.raises(SecurityValidationError):
        export_eda_report("../../evil", output_dir=tmp_path, db_path=tmp_path / "x.db")


def test_microstructure_sanitizes_infinite_returns() -> None:
    """Verify Amihud illiquidity and Kyle lambda proxy never emit +/-inf on corrupt returns."""
    n = 30
    returns = pd.Series([0.01] * n)
    returns.iloc[10] = np.inf
    returns.iloc[15] = -np.inf
    prices = pd.Series([100.0] * n)
    volumes = pd.Series([50_000.0] * n)

    illiq = compute_amihud_illiquidity(returns, prices, volumes, window=10)
    kyle = compute_kyle_lambda_proxy(returns, volumes, window=10)

    assert np.all(np.isfinite(illiq.to_numpy()))
    assert np.all(np.isfinite(kyle.to_numpy()))
