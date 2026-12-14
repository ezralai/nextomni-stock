"""Track 22 regression tests for mRMR sanitization/PRICE_COLUMN and ensemble physical floors."""

import math
from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest

from src.features.mrmr import select_mrmr_features
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.stacking import StackingForecaster


def test_mrmr_sanitizes_inf_correlations_and_validates_target_length():
    rng = np.random.default_rng(7)
    n = 40
    f1 = rng.normal(0.0, 1.0, n)
    f2 = f1 * 0.95 + rng.normal(0.0, 0.05, n)  # highly redundant with f1
    f3 = rng.normal(0.0, 1.0, n)
    X = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3})
    X.iloc[5, 0] = np.inf
    X.iloc[10, 1] = -np.inf
    y = 0.5 * np.nan_to_num(f1, posinf=0.0) + rng.normal(0.0, 0.1, n)

    receipt = select_mrmr_features(X, y, n_features_to_select=2, criterion="MID", ticker="AAPL")
    assert len(receipt.selected_features) == 2
    assert math.isfinite(receipt.mean_candidate_correlation)
    assert receipt.mean_candidate_correlation > 0.0
    assert receipt.verify_integrity() is True

    with pytest.raises(ValueError, match="must match target length"):
        select_mrmr_features(X, y[:-1], n_features_to_select=2)


@pytest.mark.parametrize("cls", [StackingForecaster, ConvexEnsembleForecaster])
def test_ensembles_enforce_physical_price_and_interval_floors(cls):
    lin = MagicMock()
    gb = MagicMock()
    lin.predict.return_value = np.array([-5.0, 100.0])
    gb.predict.return_value = np.array([-3.0, 102.0])
    lin.predict_interval.return_value = (
        np.array([-5.0, 100.0]),
        np.array([-10.0, 105.0]),  # inverted lower > pred on row 1
        np.array([-2.0, 95.0]),    # inverted upper < pred on row 1
    )
    gb.predict_interval.return_value = (
        np.array([-3.0, 102.0]),
        np.array([-8.0, 106.0]),
        np.array([-1.0, 96.0]),
    )

    model = cls(linear_forecaster=lin, gb_forecaster=gb)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(np.zeros((2, 2)), np.array([10.0, 100.0]))

    model._fitted = True
    preds = model.predict(np.zeros((2, 2)), np.array([10.0, 100.0]))
    assert np.all(preds >= 0.01)

    p_b, l_b, u_b = model.predict_interval(np.zeros((2, 2)), np.array([10.0, 100.0]))
    assert np.all(l_b >= 0.01)
    assert np.all(l_b <= p_b)
    assert np.all(p_b <= u_b)
