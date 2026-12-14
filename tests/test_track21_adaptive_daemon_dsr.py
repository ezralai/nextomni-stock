"""Track 21 regression tests for RegimeAdaptiveForecaster batch causality, EvaluationDaemon, and DSR."""

import math
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from src.evaluation.daemon import EvaluationDaemon
from src.evaluation.deflated_sharpe import evaluate_deflated_sharpe_profile
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster


def test_adaptive_ensemble_zero_batch_lookahead_and_nan_default():
    # Build deterministic mock submodels that output distinct predictions so weights are observable
    lin = MagicMock()
    gb = MagicMock()
    lin.predict.side_effect = lambda X, p: np.full(len(X), 110.0)
    gb.predict.side_effect = lambda X, p: np.full(len(X), 120.0)
    lin.predict_interval.side_effect = lambda X, p, confidence_level=0.80: (
        np.full(len(X), 110.0),
        np.full(len(X), 105.0),
        np.full(len(X), 115.0),
    )
    gb.predict_interval.side_effect = lambda X, p, confidence_level=0.80: (
        np.full(len(X), 120.0),
        np.full(len(X), 112.0),
        np.full(len(X), 128.0),
    )

    model = RegimeAdaptiveForecaster(linear_forecaster=lin, gb_forecaster=gb)
    model._fitted = True

    # Row 0: BULL_TREND (0.30 lin + 0.70 gb = 117.0)
    # Row 1: PANIC_CRISIS (0.80 lin + 0.20 gb = 112.0)
    # Row 2: NaN feature -> DEFAULT (0.50 lin + 0.50 gb = 115.0)
    X_batch = pd.DataFrame(
        {
            "price_to_sma_20": [1.05, 0.90, np.nan],
            "vol_regime_ratio": [0.95, 1.50, 1.00],
        }
    )
    p_origin = np.array([100.0, 100.0, 100.0])

    preds = model.predict(X_batch, p_origin)
    assert preds[0] == pytest.approx(117.0, abs=1e-9)
    assert preds[1] == pytest.approx(112.0, abs=1e-9)
    assert preds[2] == pytest.approx(115.0, abs=1e-9)

    # Single-row prediction for row 0 must match batch row 0 exactly (zero lookahead from rows 1-2)
    single_pred = model.predict(X_batch.iloc[[0]], np.array([100.0]))
    assert single_pred[0] == pytest.approx(preds[0], abs=1e-12)

    p_b, low_b, up_b = model.predict_interval(X_batch, p_origin)
    assert p_b[0] == pytest.approx(117.0, abs=1e-9)
    assert p_b[1] == pytest.approx(112.0, abs=1e-9)
    assert np.all(low_b <= p_b) and np.all(p_b <= up_b)
    assert model.classify_regime(X_batch.iloc[[2]]) == "DEFAULT"


def test_evaluation_daemon_validates_interval_and_survives_transient_errors(tmp_path):
    db_path = tmp_path / "daemon_track21.db"
    with pytest.raises(ValueError, match="poll_interval_seconds"):
        EvaluationDaemon(db_path=db_path, poll_interval_seconds=-1)

    daemon = EvaluationDaemon(db_path=db_path, poll_interval_seconds=1)
    with pytest.raises(ValueError, match="interval_seconds"):
        daemon.run_loop(interval_seconds=-1, max_iterations=1)
    with pytest.raises(ValueError, match="busy-spinning"):
        daemon.run_loop(interval_seconds=0, max_iterations=None)

    call_count = {"n": 0}

    def flaky_run_once():
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("transient sqlite lock")
        return {"reconciliation_metrics": {"evaluated": 1, "awaiting": 0, "pending": 0}}

    with patch.object(daemon, "run_once", side_effect=flaky_run_once), patch("time.sleep"):
        daemon.run_loop(interval_seconds=1, max_iterations=2)

    assert call_count["n"] == 2


def test_deflated_sharpe_handles_inf_and_constant_returns():
    # Constant returns plus inf/-inf should yield finite moments and valid signature
    returns = [0.001] * 25 + [float("inf"), float("-inf"), float("nan")]
    receipt = evaluate_deflated_sharpe_profile(ticker="AAPL", returns=returns, num_trials=5)
    assert receipt.sample_sessions == 25
    assert math.isfinite(receipt.skewness) and receipt.skewness == 0.0
    assert math.isfinite(receipt.kurtosis) and receipt.kurtosis == 3.0
    assert math.isfinite(receipt.deflated_sharpe_ratio)
    assert receipt.verify_integrity() is True
