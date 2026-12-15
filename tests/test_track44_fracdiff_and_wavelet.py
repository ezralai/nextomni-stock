"""Track 44 regression tests: FracDiff & Wavelet bounds, ±inf, and zero-energy guards."""

import math
import numpy as np
import pandas as pd
import pytest

from src.features.fracdiff import (
    augmented_dickey_fuller_test,
    evaluate_fracdiff_profile,
    find_optimal_d,
    fractional_differentiation_ffd,
    get_fractional_weights,
)
from src.features.wavelet import (
    compute_modwt_decomposition,
    denoise_wavelet_series,
    evaluate_wavelet_profile,
)
from src.security.validators import SecurityValidationError


def test_get_fractional_weights_rejects_invalid_bounds() -> None:
    """Reject negative/non-finite d, non-positive/non-finite threshold, and max_l < 1."""
    with pytest.raises(ValueError, match="d must be finite and >= 0"):
        get_fractional_weights(d=-0.1)
    with pytest.raises(ValueError, match="d must be finite and >= 0"):
        get_fractional_weights(d=float("nan"))
    with pytest.raises(ValueError, match="threshold must be finite and > 0"):
        get_fractional_weights(d=0.4, threshold=0.0)
    with pytest.raises(ValueError, match="threshold must be finite and > 0"):
        get_fractional_weights(d=0.4, threshold=-1e-4)
    with pytest.raises(ValueError, match="max_l must be >= 1"):
        get_fractional_weights(d=0.4, max_l=0)


def test_fracdiff_handles_inf_and_invalid_adf_lags() -> None:
    """±inf is sanitized in FFD/ADF/find_optimal_d and negative ADF lags raise ValueError."""
    with pytest.raises(ValueError, match="ADF lags must be >= 0"):
        augmented_dickey_fuller_test([1.0] * 40, lags=-1)

    rng = np.random.default_rng(7)
    series = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=120))
    series[10] = np.inf
    series[50] = -np.inf

    ffd = fractional_differentiation_ffd(series, d=0.5, threshold=1e-2)
    assert not np.isinf(ffd.dropna().to_numpy()).any()

    stat, pval, _ = augmented_dickey_fuller_test(series, lags=1)
    assert math.isfinite(stat)
    assert 0.0 <= pval <= 1.0

    opt = find_optimal_d(series, threshold=1e-2, d_step=0.25)
    assert math.isfinite(opt["optimal_d"])
    assert math.isfinite(opt["retained_memory_corr"])


def test_find_optimal_d_and_profile_validation() -> None:
    """Validate find_optimal_d step/max_d bounds and evaluate_fracdiff_profile ticker & constant series."""
    with pytest.raises(ValueError, match="d_step must be finite and > 0"):
        find_optimal_d([1.0] * 50, d_step=0.0)
    with pytest.raises(ValueError, match="max_d must be finite and >= 0"):
        find_optimal_d([1.0] * 50, max_d=-0.5)
    with pytest.raises(SecurityValidationError):
        evaluate_fracdiff_profile("BAD;DROP", pd.Series([100.0] * 50))

    # Constant series with manual target_d must yield finite 0.0 correlation, not NaN
    receipt = evaluate_fracdiff_profile(
        "AAPL",
        pd.Series([100.0] * 60),
        threshold=1e-2,
        auto_d=False,
        target_d=0.5,
    )
    assert math.isfinite(receipt.retained_memory_corr)
    assert receipt.retained_memory_corr == 0.0
    assert receipt.verify_integrity() is True


def test_wavelet_rejects_non_positive_levels() -> None:
    """Reject levels < 1 across decomposition, denoising, and profile evaluation."""
    with pytest.raises(ValueError, match="levels must be >= 1"):
        compute_modwt_decomposition([1.0, 2.0, 3.0, 4.0], levels=0)
    with pytest.raises(ValueError, match="levels must be >= 1"):
        denoise_wavelet_series([1.0, 2.0, 3.0, 4.0], levels=0)
    df = pd.DataFrame({"adj_close": [100.0 + i for i in range(20)]})
    with pytest.raises(ValueError, match="levels must be >= 1"):
        evaluate_wavelet_profile(df, ticker="MSFT", levels=0)


def test_wavelet_short_nonfinite_zero_signal_and_single_column_df() -> None:
    """Short non-finite arrays, all-zero series, ±inf rows, and 1-column DataFrames stay finite."""
    short_denoised, sigma_hat, thresh = denoise_wavelet_series([1.0, np.nan, np.inf], levels=2)
    assert np.all(np.isfinite(short_denoised))
    assert sigma_hat == 0.0 and thresh == 0.0

    # All-zero single-column DataFrame without session_date must not crash on log10(0) or columns[1]
    zero_df = pd.DataFrame({"price_only": [0.0] * 20})
    zero_receipt = evaluate_wavelet_profile(zero_df, ticker="AAPL", levels=2)
    assert zero_receipt.snr_db == 0.0
    assert zero_receipt.verify_integrity() is True

    # DataFrame with ±inf rows must filter them cleanly and produce finite SNR
    inf_df = pd.DataFrame({"adj_close": [100.0 + i for i in range(25)] + [np.inf, -np.inf]})
    inf_receipt = evaluate_wavelet_profile(inf_df, ticker="NVDA", levels=2)
    assert inf_receipt.sample_sessions == 25
    assert math.isfinite(inf_receipt.snr_db)
    assert inf_receipt.verify_integrity() is True
