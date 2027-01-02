"""Track 131: Hardening src/dashboard/app.py, forecasting.py, and live_monitor.py."""

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd

from src.dashboard.app import load_predictions_data, load_stock_observations
from src.dashboard.tabs.forecasting import render_forecasting_tab


def test_dashboard_loaders_normalize_ticker_case_for_cache_keys() -> None:
    if hasattr(load_stock_observations, "clear"):
        load_stock_observations.clear()
    if hasattr(load_predictions_data, "clear"):
        load_predictions_data.clear()

    with patch("src.dashboard.app.get_observations", return_value=pd.DataFrame()) as mock_obs:
        load_stock_observations("aapl")
        mock_obs.assert_called_once_with(ticker="AAPL")

    with patch("src.dashboard.app.get_predictions", return_value=pd.DataFrame()) as mock_pred:
        load_predictions_data(status=None, ticker="msft")
        mock_pred.assert_called_once_with(status=None, ticker="MSFT")


def test_forecasting_tab_handles_corrupt_latest_price_and_uses_targeted_cache_clear() -> None:
    bad_df = pd.DataFrame(
        {
            "session_date": ["2025-01-02", "2025-01-03"],
            "adj_close": [100.0, float("nan")],
        }
    )
    mock_st = MagicMock()
    exchange_cfg = MagicMock(currency="USD")

    with patch("src.dashboard.tabs.forecasting.st", mock_st):
        render_forecasting_tab(
            selected_exchange="XNYS",
            exchange_cfg=exchange_cfg,
            available_tickers=["AAPL"],
            selected_ticker="AAPL",
            selected_model_family="linear",
            load_market_quotes=lambda **kw: [],
            load_stock_observations=lambda t, e=None: bad_df,
            load_predictions_data=lambda **kw: pd.DataFrame(),
        )
    mock_st.warning.assert_called_once()

    # AST check: forecasting.py must not nuke global st.cache_data.clear()
    src_text = Path("src/dashboard/tabs/forecasting.py").read_text(encoding="utf-8")
    assert "st.cache_data.clear()" not in src_text
    ast.parse(src_text)
