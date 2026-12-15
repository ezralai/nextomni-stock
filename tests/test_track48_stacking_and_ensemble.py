"""Track 48 regression tests: StackingForecaster & ConvexEnsembleForecaster robustness."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.ensemble import ConvexEnsembleForecaster
from src.models.stacking import StackingForecaster


def _make_training_data(n: int = 80):
    rng = np.random.default_rng(48)
    X = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(0.0, 1.0, size=n),
            "f3": rng.normal(0.0, 1.0, size=n),
        }
    )
    p_origin = 100.0 + np.cumsum(rng.normal(0.05, 0.5, size=n))
    y_target = p_origin * (1.0 + 0.005 * X["f1"].to_numpy() + rng.normal(0.0, 0.005, size=n))
    return X, y_target, p_origin


@pytest.mark.parametrize("cls", [StackingForecaster, ConvexEnsembleForecaster])
def test_scalar_p_origin_and_corrupt_rows_in_fit(cls) -> None:
    """Scalar p_origin broadcasts cleanly and NaN/Inf/non-positive target rows are filtered."""
    X, y, _ = _make_training_data(75)
    model = cls(purge_gap=1)
    model.fit(X, y, p_origin=100.0, fit_quantiles=False)
    preds = model.predict(X.iloc[-5:], 100.0)
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.01)

    # Inject corrupt target/origin rows
    y_dirty = y.copy()
    p_dirty = np.full(len(y), 100.0)
    y_dirty[3] = np.nan
    y_dirty[7] = np.inf
    p_dirty[11] = 0.0
    p_dirty[12] = -5.0

    model_dirty = cls()
    model_dirty.fit(X, y_dirty, p_dirty, fit_quantiles=False)
    preds_dirty = model_dirty.predict(X.iloc[-3:], 100.0)
    assert np.all(np.isfinite(preds_dirty))


@pytest.mark.parametrize("cls", [StackingForecaster, ConvexEnsembleForecaster])
def test_unfitted_importances_and_mismatched_lengths(cls) -> None:
    """Unfitted get_feature_importances raises RuntimeError; mismatched fit lengths raise ValueError."""
    model = cls()
    with pytest.raises(RuntimeError, match="must be fitted"):
        model.get_feature_importances()

    X, y, p = _make_training_data(30)
    with pytest.raises(ValueError, match="Mismatched lengths"):
        model.fit(X, y[:-2], p)

    with pytest.raises(ValueError, match="No valid finite"):
        model.fit(X, np.full(30, np.nan), p)


def test_init_validation_and_stacking_serialization_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Validate convex weights / stacking split bounds and round-trip n_splits/min_fold_size."""
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track48-test-secret-key-0123456789")

    with pytest.raises(ValueError, match="weights must be finite"):
        ConvexEnsembleForecaster(weights=(-0.2, 1.2))
    with pytest.raises(ValueError, match="weights must be finite"):
        ConvexEnsembleForecaster(weights=(0.0, 0.0))
    with pytest.raises(ValueError, match="weights must be finite"):
        ConvexEnsembleForecaster(weights=(float("nan"), 0.5))

    ens = ConvexEnsembleForecaster(weights=(2.0, 6.0))
    assert ens.weights == pytest.approx((0.25, 0.75))

    with pytest.raises(ValueError, match="n_splits must be >= 1"):
        StackingForecaster(n_splits=0)
    with pytest.raises(ValueError, match="min_fold_size must be >= 1"):
        StackingForecaster(min_fold_size=0)

    X, y, p = _make_training_data(75)
    stack = StackingForecaster(n_splits=3, min_fold_size=20, purge_gap=2)
    stack.fit(X, y, p, fit_quantiles=False)

    model_path = tmp_path / "stack_t48.joblib"
    stack.save(model_path, base_dir=tmp_path)
    loaded = StackingForecaster.load(model_path, base_dir=tmp_path)
    assert loaded.n_splits == 3
    assert loaded.min_fold_size == 20
    assert loaded.purge_gap == 2
