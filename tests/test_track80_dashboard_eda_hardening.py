"""Track 80 Milestone tests for analytics_eda.py runtime error boundaries and targeted cache clearing."""

from types import SimpleNamespace
from unittest.mock import MagicMock
import pandas as pd

import src.dashboard.tabs.analytics_eda as eda_tab


class _NullSpinner:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def test_eda_tab_handles_single_row_and_corrupt_observations_gracefully(monkeypatch):
    fake_st = MagicMock()
    monkeypatch.setattr(eda_tab, "st", fake_st)

    exchange_cfg = SimpleNamespace(currency="USD")

    # 1. Single-row DataFrame must show info instead of crashing compute_stock_analytics
    single_row = pd.DataFrame(
        {"session_date": ["2025-01-02"], "adj_close": [150.0], "volume": [100_000]}
    )
    eda_tab.render_analytics_eda_tab(
        selected_exchange="XNYS",
        exchange_cfg=exchange_cfg,
        available_tickers=["AAPL"],
        selected_ticker="AAPL",
        selected_model_family="linear",
        load_market_quotes=lambda *a, **k: [],
        load_stock_observations=lambda *a, **k: single_row,
        load_predictions_data=lambda *a, **k: pd.DataFrame(),
    )
    assert fake_st.info.called
    assert not fake_st.error.called

    # 2. Corrupt prices (all NaN) must be caught by error boundary and display st.error
    fake_st.reset_mock()
    corrupt_df = pd.DataFrame(
        {"session_date": ["2025-01-02", "2025-01-03"], "adj_close": [float("nan"), float("nan")]}
    )
    eda_tab.render_analytics_eda_tab(
        selected_exchange="XNYS",
        exchange_cfg=exchange_cfg,
        available_tickers=["AAPL"],
        selected_ticker="AAPL",
        selected_model_family="linear",
        load_market_quotes=lambda *a, **k: [],
        load_stock_observations=lambda *a, **k: corrupt_df,
        load_predictions_data=lambda *a, **k: pd.DataFrame(),
    )
    assert fake_st.error.called


def test_eda_tab_sync_button_uses_targeted_cache_clear_and_catches_errors(monkeypatch):
    fake_st = MagicMock()
    fake_st.button.return_value = True
    fake_st.spinner.return_value = _NullSpinner()
    monkeypatch.setattr(eda_tab, "st", fake_st)

    cleared = {"called": False}

    def _loader(*args, **kwargs):
        return pd.DataFrame()

    _loader.clear = lambda: cleared.__setitem__("called", True)

    mock_pipe = MagicMock()
    mock_pipe.sync_stock.return_value = {"sessions_synced": 250}
    monkeypatch.setattr(eda_tab, "DataPipeline", lambda: mock_pipe)

    eda_tab.render_analytics_eda_tab(
        selected_exchange="XNYS",
        exchange_cfg=SimpleNamespace(currency="USD"),
        available_tickers=["AAPL"],
        selected_ticker="AAPL",
        selected_model_family="linear",
        load_market_quotes=lambda *a, **k: [],
        load_stock_observations=_loader,
        load_predictions_data=lambda *a, **k: pd.DataFrame(),
    )
    assert cleared["called"] is True
    assert not fake_st.cache_data.clear.called
    assert fake_st.rerun.called

    # Failure path: DataPipeline raises -> st.error shown, no uncaught exception
    fake_st.reset_mock()
    fake_st.button.return_value = True
    fake_st.spinner.return_value = _NullSpinner()
    mock_pipe.sync_stock.side_effect = RuntimeError("provider unreachable")

    eda_tab.render_analytics_eda_tab(
        selected_exchange="XNYS",
        exchange_cfg=SimpleNamespace(currency="USD"),
        available_tickers=["AAPL"],
        selected_ticker="AAPL",
        selected_model_family="linear",
        load_market_quotes=lambda *a, **k: [],
        load_stock_observations=_loader,
        load_predictions_data=lambda *a, **k: pd.DataFrame(),
    )
    assert fake_st.error.called
    assert not fake_st.rerun.called
