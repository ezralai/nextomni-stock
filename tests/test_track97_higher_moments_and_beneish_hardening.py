"""Track 97: Higher Moments & Beneish M-Score Hardening Tests."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.analytics.beneish_mscore import (
    calculate_beneish_mscore,
    classify_beneish_regime,
    evaluate_beneish_mscore_profile,
)
from src.analytics.higher_moments import (
    classify_higher_moment_risk_regime,
    compute_standardized_comoments,
    estimate_four_moment_capm_regression,
    evaluate_higher_moments_profile,
)
from src.security.validators import SecurityValidationError


def test_higher_moments_helpers_validation_and_finite_filtering() -> None:
    """Filter NaN/inf pairwise in comoments/4-moment CAPM and reject NaN/bool in regime."""
    rng = np.random.default_rng(42)
    rm = rng.normal(0.0004, 0.012, 40)
    ri = 1.1 * rm + rng.normal(0.0, 0.004, 40)
    ri[3] = np.nan
    rm[8] = np.inf

    bm, bsks, bckt = compute_standardized_comoments(ri, rm)
    assert all(np.isfinite(v) for v in (bm, bsks, bckt))

    reg_out = estimate_four_moment_capm_regression(ri, rm, risk_free_rate_ann=0.04)
    assert all(np.isfinite(v) for v in reg_out)

    with pytest.raises(ValueError, match="risk_free_rate_ann"):
        estimate_four_moment_capm_regression(ri, rm, risk_free_rate_ann=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="coskewness_beta"):
        classify_higher_moment_risk_regime(float("nan"), 1.0)
    with pytest.raises(ValueError, match="cokurtosis_beta"):
        classify_higher_moment_risk_regime(0.0, True)  # type: ignore[arg-type]


def test_higher_moments_profile_sanitization_and_db_sorting() -> None:
    """Sanitize non-positive/inf prices, reject bool lookback, and sort unsorted DB rows."""
    rng = np.random.default_rng(17)
    n = 60
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    p_a = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.014, n))), index=dates)
    p_b = pd.Series(400.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n))), index=dates)

    p_a_bad = p_a.copy()
    p_a_bad.iloc[4] = 0.0
    p_a_bad.iloc[9] = np.inf
    p_a_bad.iloc[14] = -5.0

    receipt = evaluate_higher_moments_profile(
        ticker="AAPL",
        asset_prices=p_a_bad.iloc[::-1],
        benchmark_prices=p_b.iloc[::-1],
        lookback_window=40,
    )
    assert receipt.verify_integrity() is True
    assert np.isfinite(receipt.coskewness_beta)

    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_higher_moments_profile("AAPL", p_a, benchmark_prices=p_b, lookback_window=True)  # type: ignore[arg-type]

    df_bench = pd.DataFrame({
        "session_date": [d.strftime("%Y-%m-%d") for d in dates],
        "adj_close": p_b.values,
    })
    with patch("src.data.db.get_observations", return_value=df_bench):
        r_sorted = evaluate_higher_moments_profile("AAPL", p_a.values, lookback_window=40)
    with patch("src.data.db.get_observations", return_value=df_bench.iloc[::-1]):
        r_unsorted = evaluate_higher_moments_profile("AAPL", p_a.values, lookback_window=40)
    assert r_sorted.coskewness_beta == pytest.approx(r_unsorted.coskewness_beta, rel=1e-9)


def test_beneish_validation_and_connection_close_on_error() -> None:
    """Validate ticker/bool/NaN in Beneish functions and close SQLite connection on query error."""
    with pytest.raises(ValueError, match="m_score"):
        classify_beneish_regime(float("nan"))
    with pytest.raises(ValueError, match="m_score"):
        classify_beneish_regime(True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid ticker"):
        calculate_beneish_mscore(ticker="BAD;SQL", latest_price=100.0)
    with pytest.raises(SecurityValidationError):
        evaluate_beneish_mscore_profile(ticker="BAD;SQL")
    with pytest.raises(ValueError, match="dsri"):
        calculate_beneish_mscore(ticker="AAPL", latest_price=100.0, dsri=True)  # type: ignore[arg-type]

    # Verify conn.close() is always invoked even when cursor.execute raises
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = RuntimeError("table missing")
    mock_conn.cursor.return_value = mock_cursor

    with patch("src.data.db.get_connection", return_value=mock_conn):
        receipt = evaluate_beneish_mscore_profile("AAPL")

    mock_conn.close.assert_called_once()
    assert receipt.ticker == "AAPL"
    assert receipt.verify_integrity() is True
