"""Regression tests for Track 9: Complete Path-Traversal Parity across Stacking &
RegimeAdaptive Forecasters and Numerical/Lazy Hardening in build_feature_matrix().
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.features.builder import ALL_FEATURE_COLUMNS, BASE_FEATURE_COLUMNS, build_feature_matrix
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.stacking import StackingForecaster
from src.security.validators import SecurityValidationError


@pytest.mark.parametrize("cls", [StackingForecaster, RegimeAdaptiveForecaster])
def test_stacking_and_adaptive_block_path_traversal(cls, tmp_path: Path) -> None:
    """Verify StackingForecaster and RegimeAdaptiveForecaster block '..' and base_dir escape."""
    rng = np.random.default_rng(19)
    n = 40
    X = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
            "price_to_sma_20": rng.normal(1.0, 0.02, n),
            "vol_regime_ratio": rng.uniform(0.8, 1.2, n),
        }
    )
    p = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))))
    y = p * (1.0 + rng.normal(0.001, 0.01, n))

    model = cls().fit(X, y, p, fit_quantiles=False)

    evil_path = tmp_path / "subdir" / ".." / "escape.joblib"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        model.save(evil_path)
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        cls.load(evil_path)

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_path = tmp_path / "outside.joblib"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        model.save(outside_path, base_dir=allowed_dir)
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        cls.load(outside_path, base_dir=allowed_dir)


def test_build_feature_matrix_sanitizes_zero_prices_and_lazy_microstructure() -> None:
    """Verify zero-price artifacts never emit +/-inf and microstructure is lazily computed."""
    rng = np.random.default_rng(42)
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = [100.0 * (1.0 + 0.005 * np.sin(i)) for i in range(n)]
    # Inject a corrupted zero price row mid-series
    prices[30] = 0.0

    df = pd.DataFrame(
        {
            "session_date": dates,
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": [100_000] * n,
        }
    )

    # Default include_microstructure=False skips microstructure columns and guarantees finite features
    feat_base, cols_base = build_feature_matrix(df, include_target=False, include_microstructure=False)
    assert cols_base == BASE_FEATURE_COLUMNS
    assert "amihud_illiq_21" not in feat_base.columns
    assert "cs_spread_21" not in feat_base.columns
    assert np.all(np.isfinite(feat_base[cols_base].to_numpy(dtype=float)))

    # Opt-in include_microstructure=True returns all 14 finite columns
    feat_micro, cols_micro = build_feature_matrix(df, include_target=False, include_microstructure=True)
    assert cols_micro == ALL_FEATURE_COLUMNS
    assert np.all(np.isfinite(feat_micro[cols_micro].to_numpy(dtype=float)))
