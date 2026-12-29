"""Track 76 regression tests for volatility estimators hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.volatility import (
    compute_close_to_close_volatility,
    compute_ewma_volatility,
    compute_garman_klass_volatility,
    compute_parkinson_volatility,
    compute_rogers_satchell_volatility,
    compute_yang_zhang_volatility,
    evaluate_volatility_profile,
)


def _sample_ohlc(n: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2025-01-02", periods=n, freq="B").strftime("%Y-%m-%d")
    base = 100.0 + np.linspace(0.0, 15.0, n) + np.sin(np.arange(n)) * 2.0
    return pd.DataFrame(
        {
            "session_date": dates,
            "open": base * 0.995,
            "high": base * 1.015,
            "low": base * 0.985,
            "close": base,
        }
    )


def test_volatility_profile_is_invariant_to_row_order_and_filters_inf():
    df_sorted = _sample_ohlc(30)
    df_rev = df_sorted.iloc[::-1].reset_index(drop=True)

    rec_sorted = evaluate_volatility_profile(df_sorted, ticker="AAPL", window=10)
    rec_rev = evaluate_volatility_profile(df_rev, ticker="AAPL", window=10)
    assert rec_sorted.yang_zhang_ann_pct == rec_rev.yang_zhang_ann_pct
    assert rec_sorted.close_to_close_ann_pct == rec_rev.close_to_close_ann_pct
    assert rec_sorted.ewma_ann_pct == rec_rev.ewma_ann_pct

    # Inject +inf / -inf row and confirm all outputs remain finite
    df_inf = df_sorted.copy()
    df_inf.loc[5, "high"] = np.inf
    df_inf.loc[10, "close"] = -np.inf
    rec_inf = evaluate_volatility_profile(df_inf, ticker="AAPL", window=10)
    assert math.isfinite(rec_inf.yang_zhang_ann_pct)
    assert math.isfinite(rec_inf.garman_klass_ann_pct)
    assert math.isfinite(rec_inf.parkinson_ann_pct)
    assert math.isfinite(rec_inf.ewma_ann_pct)


def test_volatility_estimators_reject_invalid_window_periods_and_lambda():
    df = _sample_ohlc(25)

    for fn in (
        compute_close_to_close_volatility,
        compute_parkinson_volatility,
        compute_garman_klass_volatility,
        compute_rogers_satchell_volatility,
        compute_yang_zhang_volatility,
    ):
        for bad_w in (True, 0, 1, -5, 5.5):
            with pytest.raises(ValueError, match="window"):
                fn(df, window=bad_w)  # type: ignore[arg-type]
        for bad_tp in (True, 0, -252, 252.5):
            with pytest.raises(ValueError, match="trading_periods"):
                fn(df, window=10, trading_periods=bad_tp)  # type: ignore[arg-type]

    for bad_lam in (True, 0.0, 1.0, -0.5, 1.5, float("nan")):
        with pytest.raises(ValueError, match="lambda_param"):
            compute_ewma_volatility(df, lambda_param=bad_lam)  # type: ignore[arg-type]
