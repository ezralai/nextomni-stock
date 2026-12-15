"""Track 39 regression tests for session_status calendar validation and probabilistic CRPS/pinball."""

from datetime import datetime
import numpy as np
import pytest

from src.data.session_status import ExchangeSessionEngine, get_exchange_calendar
from src.evaluation.probabilistic import (
    calculate_continuous_ranked_probability_score,
    calculate_pinball_loss,
)
from src.security.validators import SecurityValidationError


def test_exchange_calendar_normalizes_case_and_rejects_invalid_mic():
    cal_upper = get_exchange_calendar("XNYS")
    cal_lower = get_exchange_calendar("xnys")
    assert cal_upper is cal_lower

    with pytest.raises(SecurityValidationError):
        get_exchange_calendar("INVALID_MIC")

    status = ExchangeSessionEngine.get_status("xnys", as_of=datetime(2025, 1, 6, 11, 0))
    assert status.exchange == "XNYS"
    assert status.is_open is True


def test_crps_supports_scalar_std_broadcast_and_pinball_rejects_nan_quantile():
    y = np.array([100.0, 102.0, 105.0])
    mu = np.array([101.0, 101.5, 104.0])

    # Scalar predicted_std previously crashed with IndexError on boolean masking
    crps_scalar = calculate_continuous_ranked_probability_score(y, mu, 1.5)
    crps_vec = calculate_continuous_ranked_probability_score(y, mu, np.full(3, 1.5))
    assert crps_scalar == pytest.approx(crps_vec, abs=1e-12)
    assert crps_scalar > 0.0

    # Pinball loss must reject NaN quantile
    with pytest.raises(ValueError, match="Quantile"):
        calculate_pinball_loss(y, mu, quantile=float("nan"))

    # Scalar quantile prediction broadcast
    pb = calculate_pinball_loss(y, 102.0, quantile=0.50)
    assert pb == pytest.approx(calculate_pinball_loss(y, np.full(3, 102.0), quantile=0.50), abs=1e-12)
