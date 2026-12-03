"""Regression tests for Track 8: CPCV Fold-Scaled Stationary Return Targets
(exact price-scale invariance) and Path-Traversal Guards across Model Savers/Loaders.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.evaluation.cpcv import evaluate_cpcv_profile
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.security.validators import SecurityValidationError


def _make_cpcv_df(n: int = 160, scale: float = 1.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    rets = rng.normal(0.0008, 0.014, size=n)
    prices = [100.0 * scale]
    for r in rets[1:]:
        prices.append(prices[-1] * (1.0 + r))
    return pd.DataFrame(
        {
            "ticker": ["JPM"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": dates,
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": [1_000_000] * n,
        }
    )


def test_cpcv_stationary_return_targets_are_scale_invariant() -> None:
    """Multiplying prices by 10x must yield identical CPCV return/directional/Sharpe metrics."""
    df_1x = _make_cpcv_df(n=160, scale=1.0, seed=42)
    df_10x = _make_cpcv_df(n=160, scale=10.0, seed=42)

    r_1x = evaluate_cpcv_profile("JPM", df_1x, horizon_sessions=5, num_groups=6, test_groups=2)
    r_10x = evaluate_cpcv_profile("JPM", df_10x, horizon_sessions=5, num_groups=6, test_groups=2)

    assert r_1x.verify_integrity() is True
    assert r_10x.verify_integrity() is True
    assert np.isclose(r_1x.mae_improvement_pct, r_10x.mae_improvement_pct, atol=1e-3)
    assert np.isclose(r_1x.directional_accuracy_pct, r_10x.directional_accuracy_pct, atol=1e-3)
    assert np.isclose(r_1x.mean_oos_sharpe_ratio, r_10x.mean_oos_sharpe_ratio, atol=1e-3)
    # Price-denominated MAE scales linearly by 10x
    assert np.isclose(r_10x.mean_model_mae, r_1x.mean_model_mae * 10.0, rtol=1e-2)


@pytest.mark.parametrize(
    "cls",
    [LinearRegressionForecaster, GradientBoostingForecaster, ConvexEnsembleForecaster],
)
def test_model_loaders_and_savers_block_path_traversal(cls, tmp_path: Path) -> None:
    """Verify save() and load() reject '..' traversal components and paths escaping base_dir."""
    rng = np.random.default_rng(7)
    n = 40
    X = pd.DataFrame({"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)})
    p = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))))
    y = p * (1.0 + rng.normal(0.001, 0.01, n))

    model = cls().fit(X, y, p, fit_quantiles=False)

    # 1. Explicit '..' traversal rejected on save & load
    evil_path = tmp_path / "subdir" / ".." / "escape.joblib"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        model.save(evil_path)
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        cls.load(evil_path)

    # 2. Path outside explicit base_dir rejected on save & load
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_path = tmp_path / "outside.joblib"
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        model.save(outside_path, base_dir=allowed_dir)
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        cls.load(outside_path, base_dir=allowed_dir)
