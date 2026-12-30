"""Track 82 regression tests for Copula tail dependence alignment and RMT denoiser hardening."""

import math
import numpy as np
import pandas as pd
import pytest

from src.analytics.copula import (
    calculate_bivariate_lower_tail_dependence,
    compute_lower_tail_dependence_matrix,
)
from src.analytics.rmt_denoiser import (
    compute_marchenko_pastur_pdf,
    denoise_covariance_matrix,
    evaluate_rmt_denoising_profile,
    fit_marchenko_pastur_bounds,
)


def test_copula_preserves_date_alignment_with_staggered_nans_and_guards_threshold():
    rng = np.random.default_rng(82)
    base = rng.normal(0.0, 0.02, 80)
    # Identical series except staggered NaNs on different dates -> must still have dependence == 1.0
    a = base.copy()
    b = base.copy()
    a[5] = np.nan
    b[25] = np.nan
    df = pd.DataFrame({"A": a, "B": b})

    mat = compute_lower_tail_dependence_matrix(df, threshold=0.10, method="hybrid")
    assert mat.loc["A", "B"] == pytest.approx(1.0, abs=1e-6)

    # NaN threshold must return (0.0, 0.0, 0.0) instead of NaN
    u = np.linspace(0.02, 0.98, 40)
    assert calculate_bivariate_lower_tail_dependence(u, u, threshold=float("nan")) == (0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="Unknown method"):
        compute_lower_tail_dependence_matrix(df, method="invalid_method")


def test_rmt_denoiser_handles_identity_spectrum_and_validates_inputs():
    # Identity correlation matrix has all eigenvalues == 1.0 (zero-variance KDE case)
    sigma2, l_min, l_plus = fit_marchenko_pastur_bounds(np.ones(5), q=10.0)
    assert math.isfinite(sigma2) and math.isfinite(l_min) and math.isfinite(l_plus)

    denoised_cov, lp, fs, n_sig, raw_c, den_c = denoise_covariance_matrix(
        np.eye(4) * 0.0004, sample_sessions=60
    )
    assert denoised_cov.shape == (4, 4)
    assert np.all(np.isfinite(denoised_cov))
    assert math.isfinite(lp) and math.isfinite(fs) and n_sig >= 1

    with pytest.raises(ValueError, match="pts"):
        compute_marchenko_pastur_pdf(1.0, 5.0, pts=1)
    with pytest.raises(ValueError, match="finite"):
        cov_bad = np.eye(3)
        cov_bad[0, 1] = np.nan
        denoise_covariance_matrix(cov_bad, sample_sessions=30)
    with pytest.raises(ValueError, match="Lookback sessions"):
        evaluate_rmt_denoising_profile(tickers=["AAPL", "MSFT"], lookback_sessions=40.5)  # type: ignore[arg-type]
