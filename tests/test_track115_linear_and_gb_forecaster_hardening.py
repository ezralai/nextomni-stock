"""Track 115: LinearRegressionForecaster & GradientBoostingForecaster Hardening Tests."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.security.audit import sign_model_artifact


def _make_dataset(n: int = 40):
    rng = np.random.default_rng(115)
    X = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, size=n),
        "f2": rng.normal(0.0, 1.0, size=n),
    })
    p = np.full(n, 100.0)
    y = p * (1.0 + 0.01 * X["f1"].to_numpy() + rng.normal(0.0, 0.002, size=n))
    return X, y, p


def test_forecaster_hyperparameters_reject_bool_and_non_integral() -> None:
    """Reject bool alpha/l2_regularization and bool/float tree integers."""
    with pytest.raises(ValueError, match="alpha"):
        LinearRegressionForecaster(alpha=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_depth"):
        GradientBoostingForecaster(max_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_depth"):
        GradientBoostingForecaster(max_depth=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_samples_leaf"):
        GradientBoostingForecaster(min_samples_leaf=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="l2_regularization"):
        GradientBoostingForecaster(l2_regularization=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_iter"):
        GradientBoostingForecaster(max_iter=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="random_state"):
        GradientBoostingForecaster(random_state=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_predict_and_interval_reject_invalid_origin_and_missing_features(cls) -> None:
    """Reject NaN/inf/non-positive/bool/mismatched p_origin, empty X, and missing columns."""
    X, y, p = _make_dataset(40)
    model = cls().fit(X, y, p)

    # Invalid p_origin values
    for bad_origin in [0.0, -10.0, float("nan"), float("inf"), True]:
        with pytest.raises(ValueError, match="p_origin"):
            model.predict(X.iloc[:3], bad_origin)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="p_origin"):
            model.predict_interval(X.iloc[:3], bad_origin)  # type: ignore[arg-type]

    # Length mismatch in p_origin
    with pytest.raises(ValueError, match="p_origin length mismatch"):
        model.predict(X.iloc[:3], np.array([100.0, 100.0]))

    # Missing DataFrame column & ndarray feature count mismatch
    with pytest.raises(ValueError, match="Missing required feature columns"):
        model.predict(X[["f1"]].iloc[:3], 100.0)
    with pytest.raises(ValueError, match="Feature count mismatch"):
        model.predict(np.zeros((3, 5)), 100.0)

    # Empty X at predict / predict_interval / explain_forecast
    with pytest.raises(ValueError, match="empty feature matrix"):
        model.predict(X.iloc[:0], 100.0)
    with pytest.raises(ValueError, match="empty feature matrix"):
        model.predict_interval(X.iloc[:0], 100.0)
    with pytest.raises(ValueError, match="empty feature matrix"):
        model.explain_forecast(X.iloc[:0])

    # Bool confidence_level
    with pytest.raises(ValueError, match="confidence_level"):
        model.predict_interval(X.iloc[:3], 100.0, confidence_level=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", [LinearRegressionForecaster, GradientBoostingForecaster])
def test_load_rejects_corrupted_artifact_schema(cls, tmp_path: Path) -> None:
    """Signed artifact missing required keys must raise ValueError cleanly on load."""
    artifact_path = tmp_path / "corrupt_model.joblib"
    joblib.dump({"unexpected": 123}, artifact_path)
    sign_model_artifact(artifact_path)

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        cls.load(artifact_path, verify_signature=True, base_dir=tmp_path)
