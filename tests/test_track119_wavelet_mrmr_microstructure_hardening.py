"""Track 119: Wavelet, mRMR, and Microstructure Feature Store Hardening Tests."""

import numpy as np
import pandas as pd
import pytest

from src.features.microstructure import (
    compute_amihud_illiquidity,
    compute_corwin_schultz_spread,
    compute_kyle_lambda_proxy,
    evaluate_liquidity_profile,
)
from src.features.mrmr import evaluate_mrmr_profile, select_mrmr_features
from src.features.wavelet import (
    compute_modwt_decomposition,
    denoise_wavelet_series,
    evaluate_wavelet_profile,
)


def test_wavelet_rejects_bool_float_levels_and_sorts_datetime_index() -> None:
    """Reject bool/float levels and sort unsorted DatetimeIndex before MODWT decomposition."""
    rng = np.random.default_rng(119)
    dates = pd.date_range("2025-01-01", periods=40, freq="B")
    s = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 1.0, 40)), index=dates)

    with pytest.raises(ValueError, match="levels"):
        compute_modwt_decomposition(s, levels=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="levels"):
        compute_modwt_decomposition(s, levels=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="levels"):
        denoise_wavelet_series(s, levels=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="levels"):
        evaluate_wavelet_profile(pd.DataFrame({"adj_close": s.values}), ticker="AAPL", levels=True)  # type: ignore[arg-type]

    den_sorted, sig1, thr1 = denoise_wavelet_series(s, levels=2)
    den_unsorted, sig2, thr2 = denoise_wavelet_series(s.iloc[::-1], levels=2)
    assert np.allclose(den_sorted, den_unsorted)
    assert sig1 == sig2 and thr1 == thr2


def test_mrmr_rejects_bool_and_non_integral_parameters() -> None:
    """Reject bool/float/non-positive n_features, horizon_sessions, and random_state."""
    rng = np.random.default_rng(119)
    X = pd.DataFrame({"f1": rng.normal(size=30), "f2": rng.normal(size=30)})
    y = rng.normal(size=30)

    with pytest.raises(ValueError, match="n_features_to_select"):
        select_mrmr_features(X, y, n_features_to_select=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_features_to_select"):
        select_mrmr_features(X, y, n_features_to_select=0)
    with pytest.raises(ValueError, match="horizon_sessions"):
        select_mrmr_features(X, y, horizon_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="random_state"):
        select_mrmr_features(X, y, random_state=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="horizon_sessions"):
        evaluate_mrmr_profile("AAPL", horizon_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_features"):
        evaluate_mrmr_profile("AAPL", horizon_sessions=1, n_features=True)  # type: ignore[arg-type]


def test_microstructure_rejects_bool_float_windows_and_neutralizes_non_positive_prices() -> None:
    """Reject bool/float windows and neutralize non-positive prices in liquidity evaluation."""
    s = pd.Series([100.0 + i for i in range(25)])
    r = s.pct_change(fill_method=None).fillna(0.0)
    v = pd.Series([1e6] * 25)

    with pytest.raises(ValueError, match="Amihud window"):
        compute_amihud_illiquidity(r, s, v, window=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Corwin-Schultz window"):
        compute_corwin_schultz_spread(s * 1.01, s * 0.99, window=5.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Kyle lambda window"):
        compute_kyle_lambda_proxy(r, v, window=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Liquidity window"):
        evaluate_liquidity_profile(pd.DataFrame({"adj_close": s}), window=True)  # type: ignore[arg-type]

    df = pd.DataFrame({
        "session_date": [f"2025-01-{i + 1:02d}" for i in range(25)],
        "adj_close": s.values.copy(),
        "volume": v.values.copy(),
    })
    df.loc[4, "adj_close"] = 0.0
    df.loc[9, "adj_close"] = -10.0

    receipt = evaluate_liquidity_profile(df, ticker="AAPL", window=10)
    assert np.isfinite(receipt.mean_amihud_illiq)
    assert np.isfinite(receipt.latest_amihud_illiq)
    assert receipt.mean_dollar_volume >= 0.0
