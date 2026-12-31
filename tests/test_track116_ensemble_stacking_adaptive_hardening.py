"""Track 116: ConvexEnsemble, RegimeAdaptive, and Stacking Forecaster Hardening Tests."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.stacking import StackingForecaster
from src.security.audit import sign_model_artifact


def test_ensemble_and_stacking_hyperparameter_bool_and_bounds() -> None:
    """Reject bool/non-integer/negative hyperparameters in ConvexEnsemble, Adaptive, and Stacking."""
    with pytest.raises(ValueError, match="weights"):
        ConvexEnsembleForecaster(weights=(True, 0.5))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_splits"):
        ConvexEnsembleForecaster(n_splits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_splits"):
        ConvexEnsembleForecaster(n_splits=1)
    with pytest.raises(ValueError, match="purge_gap"):
        ConvexEnsembleForecaster(purge_gap=-1)
    with pytest.raises(ValueError, match="purge_gap"):
        ConvexEnsembleForecaster(purge_gap=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Regime weights"):
        RegimeAdaptiveForecaster(regime_weights={"BULL_TREND": (True, 0.5)})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="n_splits"):
        StackingForecaster(n_splits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_fold_size"):
        StackingForecaster(min_fold_size=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="purge_gap"):
        StackingForecaster(purge_gap=-1)
    with pytest.raises(ValueError, match="purge_gap"):
        StackingForecaster(purge_gap=True)  # type: ignore[arg-type]


def test_adaptive_explain_forecast_aligns_series_columns() -> None:
    """Passing a pd.Series with reordered or extra columns to explain_forecast must align by name."""
    rng = np.random.default_rng(116)
    n = 40
    X = pd.DataFrame({
        "price_to_sma_20": rng.uniform(0.95, 1.05, size=n),
        "vol_regime_ratio": rng.uniform(0.8, 1.4, size=n),
        "lag_return_1": rng.normal(0.0, 0.015, size=n),
    })
    p = np.full(n, 100.0)
    y = p * (1.0 + 0.1 * X["lag_return_1"].to_numpy() + rng.normal(0.0, 0.002, size=n))

    model = RegimeAdaptiveForecaster().fit(X, y, p, fit_quantiles=False)

    # Reordered Series with an extra metadata column
    sample_series = pd.Series({
        "extra_col": 999.0,
        "lag_return_1": float(X["lag_return_1"].iloc[-1]),
        "vol_regime_ratio": float(X["vol_regime_ratio"].iloc[-1]),
        "price_to_sma_20": float(X["price_to_sma_20"].iloc[-1]),
    })
    exp_series = model.explain_forecast(sample_series)
    exp_df = model.explain_forecast(X.iloc[-1:])
    assert exp_series == exp_df


@pytest.mark.parametrize(
    "cls",
    [ConvexEnsembleForecaster, RegimeAdaptiveForecaster, StackingForecaster],
)
def test_ensemble_load_rejects_corrupted_artifact_schema(cls, tmp_path: Path, monkeypatch) -> None:
    """Signed artifact missing required submodels must raise ValueError instead of loading unfitted shells."""
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track116-test-secret-0123456789abcdef")
    artifact_path = tmp_path / f"{cls.__name__}_corrupt.joblib"
    joblib.dump({"unexpected_key": True}, artifact_path)
    sign_model_artifact(artifact_path)

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        cls.load(artifact_path, base_dir=tmp_path)
