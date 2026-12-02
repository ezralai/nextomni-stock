"""Regression tests for Track 6: ConvexEnsembleForecaster purged chronological OOF
(eliminating KFold future lookahead) and calibrated residual_std_ across all 3 ensembles.
"""

from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import pytest

from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.multi_horizon import MultiHorizonForecaster
from src.models.stacking import StackingForecaster


def _make_vol_dataset(n: int = 90, sigma: float = 0.01, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
            "price_to_sma_20": rng.normal(1.01, 0.02, n),
            "vol_regime_ratio": rng.uniform(0.85, 1.10, n),
        }
    )
    p = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0005, sigma, n))))
    y = p * (1.0 + 0.002 * X["f1"] + rng.normal(0.0, sigma, n))
    return X, y, p


def test_convex_ensemble_strictly_chronological_purged_oof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove ConvexEnsembleForecaster never trains on future indices and enforces purge_gap."""
    X, y, p = _make_vol_dataset(n=90, sigma=0.015)

    recorded_train_max_indices: List[int] = []
    orig_fit = LinearRegressionForecaster.fit

    def spy_fit(self, X_sub, y_sub, p_sub, **kw):
        if len(X_sub) < len(X):  # OOF fold fit (not final full fit)
            recorded_train_max_indices.append(int(X_sub.index.max()))
        return orig_fit(self, X_sub, y_sub, p_sub, **kw)

    monkeypatch.setattr(LinearRegressionForecaster, "fit", spy_fit)

    purge_gap = 4
    ens = ConvexEnsembleForecaster(n_splits=3, purge_gap=purge_gap)
    ens.fit(X, y, p, fit_quantiles=False)

    assert len(recorded_train_max_indices) == 3
    # Expanding chronological folds must have strictly increasing max training indices
    assert recorded_train_max_indices[0] < recorded_train_max_indices[1] < recorded_train_max_indices[2]
    # And never include the last purge_gap + 1 rows in any OOF training fold
    assert max(recorded_train_max_indices) < len(X) - purge_gap


@pytest.mark.parametrize(
    "cls",
    [ConvexEnsembleForecaster, RegimeAdaptiveForecaster, StackingForecaster],
)
def test_all_ensembles_calibrate_and_persist_residual_std(cls, tmp_path: Path) -> None:
    """Verify residual_std_ scales with return volatility and survives save/load."""
    X_lo, y_lo, p_lo = _make_vol_dataset(n=90, sigma=0.004, seed=1)
    X_hi, y_hi, p_hi = _make_vol_dataset(n=90, sigma=0.045, seed=1)

    m_lo = cls().fit(X_lo, y_lo, p_lo, fit_quantiles=False)
    m_hi = cls().fit(X_hi, y_hi, p_hi, fit_quantiles=False)

    assert hasattr(m_lo, "residual_std_")
    assert hasattr(m_hi, "residual_std_")
    assert m_lo.residual_std_ > 0
    assert m_hi.residual_std_ > m_lo.residual_std_ * 3.0

    # Persist and reload
    artifact = tmp_path / f"{cls.__name__}.joblib"
    m_hi.save(artifact)
    loaded = cls.load(artifact)
    assert np.isclose(loaded.residual_std_, m_hi.residual_std_)


def test_multi_horizon_propagates_purge_gap_to_convex_ensemble() -> None:
    """Verify MultiHorizonForecaster sets horizon-matched purge_gap on ConvexEnsembleForecaster."""
    mh = MultiHorizonForecaster(model_family="ensemble")
    assert mh.models["1_SESSION"].purge_gap == 0
    assert mh.models["5_SESSIONS"].purge_gap == 4
    assert mh.models["21_SESSIONS"].purge_gap == 20
