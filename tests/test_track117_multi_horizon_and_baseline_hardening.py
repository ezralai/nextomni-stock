"""Track 117: MultiHorizonForecaster & PersistenceBaselineModel Hardening Tests."""

from pathlib import Path
from unittest.mock import patch
import joblib
import pandas as pd
import pytest

from src.models.baseline import PersistenceBaselineModel
from src.models.multi_horizon import MultiHorizonForecaster
from src.security.audit import sign_model_artifact


def test_multi_horizon_param_validation_and_corrupt_metadata(tmp_path: Path, monkeypatch) -> None:
    """Reject bool/non-finite alpha, non-integral walk-forward params, and corrupt metadata.joblib."""
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track117-test-secret-0123456789abcdef")

    with pytest.raises(ValueError, match="alpha"):
        MultiHorizonForecaster(model_family="gradient_boosting", alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="alpha"):
        MultiHorizonForecaster(model_family="gradient_boosting", alpha=-0.5)

    mh = MultiHorizonForecaster(model_family="linear")
    with pytest.raises(ValueError, match="min_train_sessions"):
        mh.evaluate_walk_forward_all(pd.DataFrame(), min_train_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_train_sessions"):
        mh.evaluate_walk_forward_all(pd.DataFrame(), min_train_sessions=120.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="step_size"):
        mh.evaluate_walk_forward_all(pd.DataFrame(), min_train_sessions=20, step_size=True)  # type: ignore[arg-type]

    # Corrupted metadata.joblib (list instead of dict) must raise ValueError cleanly
    model_dir = tmp_path / "multi_horizon_AAPL"
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_file = model_dir / "metadata.joblib"
    joblib.dump(["corrupted_not_a_dict"], meta_file)
    sign_model_artifact(meta_file)

    with pytest.raises(ValueError, match="Invalid or corrupted metadata"):
        MultiHorizonForecaster.load_models(tmp_path, "AAPL", verify_signature=True)


def test_baseline_horizon_validation_and_unsorted_db_observations() -> None:
    """Reject bool/float horizon_sessions and sort unsorted DB rows before selecting latest origin."""
    model = PersistenceBaselineModel()

    with pytest.raises(ValueError, match="horizon_sessions"):
        model.generate_future_forecast("AAPL", "XNYS", horizon_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon_sessions"):
        model.generate_future_forecast("AAPL", "XNYS", horizon_sessions=1.5)  # type: ignore[arg-type]

    df_unsorted = pd.DataFrame({
        "session_date": ["2025-01-03", "2025-01-02", "2025-01-06"],
        "adj_close": [150.0, 145.0, 162.5],
        "close": [150.0, 145.0, 162.5],
    }).iloc[::-1]

    with patch("src.models.baseline.get_observations", return_value=df_unsorted):
        res = model.generate_future_forecast("AAPL", "XNYS", horizon_sessions=1)

    assert res["forecast_origin_date"] == "2025-01-06"
    assert res["forecast_origin_price"] == pytest.approx(162.5)
    assert res["predicted_price"] == pytest.approx(162.5)
