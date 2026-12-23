"""Track 63 regression tests: Microstructure & mRMR window bounds, +/-inf sanitization, and positive origins."""

import math
import numpy as np
import pandas as pd
import pytest

from src.features.microstructure import (
    compute_amihud_illiquidity,
    compute_corwin_schultz_spread,
    compute_kyle_lambda_proxy,
    evaluate_liquidity_profile,
)
from src.features.mrmr import select_mrmr_features


def test_microstructure_validates_window_and_sanitizes_inf_and_missing_date() -> None:
    """Reject window < 1 across all microstructure estimators and keep +/-inf / missing session_date finite."""
    s = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
    v = pd.Series([1000.0, 1200.0, 1100.0, 1300.0, 1400.0])
    r = s.pct_change(fill_method=None).fillna(0.0)

    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_amihud_illiquidity(r, s, v, window=0)
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_corwin_schultz_spread(s * 1.01, s * 0.99, window=0)
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_kyle_lambda_proxy(r, v, window=0)
    with pytest.raises(ValueError, match="window must be >= 1"):
        evaluate_liquidity_profile(pd.DataFrame(), window=0)

    # Inject +/-inf and negative volume into DataFrame without session_date
    n = 25
    df = pd.DataFrame(
        {
            "adj_close": [100.0 + i for i in range(n - 1)] + [np.inf],
            "high": [101.0 + i for i in range(n - 1)] + [np.inf],
            "low": [99.0 + i for i in range(n - 1)] + [-np.inf],
            "volume": [500_000.0] * (n - 2) + [-1000.0, np.inf],
        }
    )
    receipt = evaluate_liquidity_profile(df, ticker="JPM", window=10)
    assert math.isfinite(receipt.mean_amihud_illiq)
    assert math.isfinite(receipt.latest_amihud_illiq)
    assert math.isfinite(receipt.mean_corwin_schultz_spread_pct)
    assert math.isfinite(receipt.mean_dollar_volume)

    with pytest.raises(ValueError, match="not found"):
        evaluate_liquidity_profile(df.drop(columns=["adj_close"]), ticker="JPM")


def test_mrmr_first_selected_score_is_rounded_consistently() -> None:
    """First selected feature in mrmr_scores is rounded to 4 decimals consistently with subsequent steps."""
    rng = np.random.default_rng(63)
    n = 60
    X = pd.DataFrame(
        {
            "sig1": rng.normal(0.0, 1.0, size=n),
            "sig2": rng.normal(0.0, 1.0, size=n),
            "sig3": rng.normal(0.0, 1.0, size=n),
        }
    )
    y = 0.5 * X["sig1"].to_numpy() + rng.normal(0.0, 0.1, size=n)
    receipt = select_mrmr_features(X, y, n_features_to_select=2, criterion="MID", ticker="JPM")
    first = receipt.selected_features[0]
    assert receipt.mrmr_scores[first] == round(receipt.mrmr_scores[first], 4)
    assert receipt.verify_integrity() is True
