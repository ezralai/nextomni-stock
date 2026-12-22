"""Track 61 regression tests: Evaluation metrics parameter contracts and non-positive origin filtering."""

import math
import numpy as np
import pytest

from src.evaluation.metrics import (
    calculate_diebold_mariano_test,
    calculate_directional_significance,
    calculate_information_ratio,
    calculate_mape,
)


def test_diebold_mariano_and_directional_significance_validate_contracts() -> None:
    """DM test validates horizon >= 1, loss in {mae, mse}, and alpha in (0, 1); binomial validates alpha."""
    y = np.array([100.0, 102.0, 104.0, 103.0, 105.0])
    m = np.array([100.5, 101.5, 103.5, 103.2, 104.8])
    b = np.array([99.0, 100.0, 102.0, 104.0, 103.0])

    with pytest.raises(ValueError, match="horizon must be >= 1"):
        calculate_diebold_mariano_test(y, m, b, horizon=0)
    with pytest.raises(ValueError, match="loss must be 'mae' or 'mse'"):
        calculate_diebold_mariano_test(y, m, b, loss="rmse")
    with pytest.raises(ValueError, match="alpha must be finite"):
        calculate_diebold_mariano_test(y, m, b, alpha=float("nan"))
    with pytest.raises(ValueError, match="alpha must be finite"):
        calculate_diebold_mariano_test(y, m, b, alpha=1.0)

    # Uppercase loss normalizes cleanly
    res = calculate_diebold_mariano_test(y, m, b, loss="MSE")
    assert res["loss"] == "mse"

    with pytest.raises(ValueError, match="alpha must be finite"):
        calculate_directional_significance(b, y, m, alpha=0.0)
    with pytest.raises(ValueError, match="alpha must be finite"):
        calculate_directional_significance(b, y, m, alpha=float("nan"))


def test_information_ratio_drops_non_positive_origins_and_mape_validates_epsilon() -> None:
    """Zero/negative origin prices are excluded from IR instead of dividing by 1e-8; MAPE validates epsilon."""
    orig = np.array([0.0, -10.0, 100.0, 100.0, 100.0, 100.0])
    act = np.array([50.0, 50.0, 102.0, 98.0, 103.0, 97.0])
    pred = np.array([50.0, 50.0, 101.0, 99.0, 101.0, 99.0])

    ir_with_bad = calculate_information_ratio(orig, act, pred)
    ir_clean = calculate_information_ratio(orig[2:], act[2:], pred[2:])
    assert math.isfinite(ir_with_bad)
    assert ir_with_bad == pytest.approx(ir_clean)

    # All non-positive origins safely return 0.0
    assert calculate_information_ratio([0.0, -5.0], [10.0, 10.0], [11.0, 11.0]) == 0.0

    with pytest.raises(ValueError, match="epsilon must be finite and > 0"):
        calculate_mape([100.0], [101.0], epsilon=0.0)
