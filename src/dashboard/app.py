"""NextOmni Stock (nextomni-stock) Interactive Intelligence Dashboard.

A portfolio-grade financial application providing:
1. Live Market Overview (Quotes, session statuses, data latency badges)
2. Stock Analytics & EDA (Interactive Plotly charts, SMAs, volatility, drawdowns)
3. Multi-Horizon Price Forecasting (1, 5, 21 trading sessions direct models)
4. Prediction Tracking & Audit Log (Predicted vs Actual reconciliation)
5. Model Performance & Walk-Forward Validation (Backtest metrics and feature weights)
"""

from pathlib import Path
from typing import List, Optional
import pandas as pd
import streamlit as st

from src.config import (
    INITIAL_TICKERS,
    SUPPORTED_EXCHANGES,
)
from src.data.db import get_observations, get_predictions, init_db
from src.data.monitor import MarketMonitorService, MarketQuote
from src.security.validators import validate_ticker


@st.cache_resource
def _ensure_db_initialized() -> bool:
    """Initialize SQLite schema once per Streamlit server process (never at module import time)."""
    init_db()
    return True


@st.cache_resource
def _get_monitor_service() -> MarketMonitorService:
    """Reuse a single MarketMonitorService instance per Streamlit process to preserve provider caches."""
    return MarketMonitorService()


# -----------------------------------------------------------------------------
# Data Loading & Caching Helpers
# -----------------------------------------------------------------------------
@st.cache_data(ttl=30)
def _load_cached_market_quotes() -> List[MarketQuote]:
    """Fetch live quotes with 30s Streamlit TTL caching via shared monitor service."""
    return _get_monitor_service().get_multi_quotes(force_refresh=False)


def load_market_quotes(force_refresh: bool = False) -> List[MarketQuote]:
    """Fetch live quotes with operational session state across all default tickers."""
    if force_refresh:
        _load_cached_market_quotes.clear()
        return _get_monitor_service().get_multi_quotes(force_refresh=True)
    return _load_cached_market_quotes()


@st.cache_data(ttl=60)
def load_stock_observations(ticker: str, exchange: Optional[str] = None) -> pd.DataFrame:
    """Fetch historical observations dataframe from SQLite."""
    clean_ticker = validate_ticker(ticker)
    return get_observations(ticker=clean_ticker)


@st.cache_data(ttl=15)
def load_predictions_data(status: Optional[str] = None, ticker: Optional[str] = None) -> pd.DataFrame:
    """Fetch recorded predictions and evaluations from SQLite."""
    clean_ticker = validate_ticker(ticker) if ticker else None
    return get_predictions(status=status, ticker=clean_ticker)


# -----------------------------------------------------------------------------
# Main Dashboard UI Renderer
# -----------------------------------------------------------------------------
def render_dashboard() -> None:
    """Render the full interactive Streamlit dashboard layout and modular tabs."""
    st.set_page_config(
        page_title="NextOmni Stock | Quantitative Intelligence",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _ensure_db_initialized()

    css_path = Path(__file__).parent / "assets" / "omni-theme.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    st.sidebar.title("NextOmni Stock")
    st.sidebar.caption("Dual-Exchange Quantitative Intelligence Service")

    with st.sidebar.expander("🌐 NextOmni Ecosystem Switcher", expanded=False):
        st.markdown(
            """
            - 🏠 **[Master Portal (5000)](http://localhost:5000)**
            - 🧘 **[NextOmni Life (3000)](http://localhost:3000)**
            - 🎓 **[NextOmni Study (3001)](http://localhost:3001)**
            - 💳 **[NextOmni Finance (3002)](http://localhost:3002)**
            - 🧠 **[NextOmni Intel (8000)](http://localhost:8000/docs)**
            - 📈 **NextOmni Stock (Active)**
            """
        )

    raw_exchange = st.sidebar.selectbox(
        "Select Exchange",
        options=list(SUPPORTED_EXCHANGES.keys()),
        format_func=lambda k: f"{SUPPORTED_EXCHANGES[k].name} ({k})",
    )
    from src.security.validators import validate_exchange, validate_model_family, validate_ticker

    selected_exchange = validate_exchange(raw_exchange)
    exchange_cfg = SUPPORTED_EXCHANGES[selected_exchange]
    available_tickers = INITIAL_TICKERS.get(selected_exchange, [])

    raw_ticker = st.sidebar.selectbox(
        "Select Stock Ticker",
        options=available_tickers,
        index=0,
    )
    selected_ticker = validate_ticker(raw_ticker)

    raw_model = st.sidebar.selectbox(
        "Forecasting Architecture",
        options=["stacking", "adaptive_ensemble", "ensemble", "gradient_boosting", "linear"],
        format_func=lambda x: {
            "stacking": "🏆 Stacking Meta-Learner (Out-of-Fold Super Learner)",
            "adaptive_ensemble": "🧠 Dynamic Regime-Adaptive (Market-State Conditional)",
            "ensemble": "🛡️⚡ Convex Ensemble (Ridge + GBDT)",
            "gradient_boosting": "⚡ Gradient Boosting (Non-Linear)",
            "linear": "📈 Ridge Regression (Linear)",
        }.get(x, x),
    )

    selected_model_family = validate_model_family(raw_model)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        **System Parameters:**
        - **Active Model:** `{selected_model_family}`
        - **MIC:** `{exchange_cfg.mic}`
        - **Timezone:** `{exchange_cfg.timezone}`
        - **Currency:** `{exchange_cfg.currency}`
        - **Hours:** `{exchange_cfg.session_open} - {exchange_cfg.session_close}`
        """
    )

    tab_ctx = dict(
        selected_exchange=selected_exchange,
        exchange_cfg=exchange_cfg,
        available_tickers=available_tickers,
        selected_ticker=selected_ticker,
        selected_model_family=selected_model_family,
        load_market_quotes=load_market_quotes,
        load_stock_observations=load_stock_observations,
        load_predictions_data=load_predictions_data,
    )

    tabs = st.tabs([
        "🔴 Live Market Monitor",
        "📊 Stock Analytics & EDA",
        "🔮 Multi-Horizon Forecasts",
        "📋 Prediction Audit Log",
        "🏆 Model Performance",
    ])

    with tabs[0]:
        from src.dashboard.tabs.live_monitor import render_live_monitor_tab
        render_live_monitor_tab(**tab_ctx)

    with tabs[1]:
        from src.dashboard.tabs.analytics_eda import render_analytics_eda_tab
        render_analytics_eda_tab(**tab_ctx)

    with tabs[2]:
        from src.dashboard.tabs.forecasting import render_forecasting_tab
        render_forecasting_tab(**tab_ctx)

    with tabs[3]:
        from src.dashboard.tabs.audit_log import render_audit_log_tab
        render_audit_log_tab(**tab_ctx)

    with tabs[4]:
        from src.dashboard.tabs.model_performance import render_model_performance_tab
        render_model_performance_tab(**tab_ctx)


if __name__ == "__main__":
    render_dashboard()
