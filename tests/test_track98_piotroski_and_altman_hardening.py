"""Track 98: Piotroski F-Score & Altman Z-Score Hardening Tests."""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.analytics.altman_zscore import (
    calculate_altman_zscore,
    classify_solvency_regime,
    evaluate_solvency_profile,
)
from src.analytics.piotroski_fscore import (
    calculate_piotroski_fscore,
    classify_fscore_regime,
    evaluate_piotroski_fscore_profile,
)


def test_piotroski_validation_and_connection_close_on_error() -> None:
    """Validate F-score bounds/bool/ticker and ensure SQLite conn closes on exception."""
    with pytest.raises(ValueError, match="f_score"):
        classify_fscore_regime(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="f_score"):
        classify_fscore_regime(10)
    with pytest.raises(ValueError, match="f_score"):
        classify_fscore_regime(-1)
    with pytest.raises(ValueError, match="f_score"):
        classify_fscore_regime(4.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid ticker"):
        calculate_piotroski_fscore(ticker="BAD;SQL", latest_price=100.0)
    with pytest.raises(ValueError, match="net_income"):
        calculate_piotroski_fscore(ticker="AAPL", latest_price=100.0, net_income=True)  # type: ignore[arg-type]

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = RuntimeError("table missing")
    mock_conn.cursor.return_value = mock_cursor

    with patch("src.data.db.get_connection", return_value=mock_conn):
        receipt = evaluate_piotroski_fscore_profile("AAPL")

    mock_conn.close.assert_called_once()
    assert receipt.ticker == "AAPL"
    assert receipt.verify_integrity() is True


def test_altman_validation_and_unsorted_corrupt_db_prices() -> None:
    """Validate Altman/Ohlson inputs and sort/sanitize DB close prices."""
    with pytest.raises(ValueError, match="altman_z"):
        classify_solvency_regime(float("nan"), 5.0, False)
    with pytest.raises(ValueError, match="default_prob_pct"):
        classify_solvency_regime(3.0, True, False)  # type: ignore[arg-type]

    base_kwargs = dict(
        ticker="AAPL",
        latest_price=100.0,
        total_assets=10000.0,
        total_liabilities=4000.0,
        working_capital=2000.0,
        retained_earnings=3000.0,
        ebit=1200.0,
        sales=8000.0,
        market_cap=15000.0,
        current_assets=3500.0,
        current_liabilities=1500.0,
        net_income=900.0,
        funds_from_operations=1300.0,
    )
    with pytest.raises(ValueError, match="latest_price must be strictly positive"):
        calculate_altman_zscore(**{**base_kwargs, "latest_price": -1.0})
    with pytest.raises(ValueError, match="total_assets must be strictly positive"):
        calculate_altman_zscore(**{**base_kwargs, "total_assets": 0.0})
    with pytest.raises(ValueError, match="total_liabilities must be non-negative"):
        calculate_altman_zscore(**{**base_kwargs, "total_liabilities": -5.0})
    with pytest.raises(ValueError, match="ebit"):
        calculate_altman_zscore(**{**base_kwargs, "ebit": True})  # type: ignore[arg-type]

    # Unsorted DB rows with corrupt inf/negative prices must select latest valid positive close
    df_obs = pd.DataFrame({
        "session_date": ["2025-01-03", "2025-01-01", "2025-01-04", "2025-01-02"],
        "close": [155.0, 100.0, np.inf, 120.0],
    })
    with patch("src.data.db.get_observations", return_value=df_obs):
        receipt = evaluate_solvency_profile("AAPL")

    assert receipt.latest_price == pytest.approx(155.0)
    assert receipt.verify_integrity() is True
