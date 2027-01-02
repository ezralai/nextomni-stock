"""Multi-Horizon Forecasting tab for NextOmni Stock dashboard."""

import math
from typing import Any, Callable, Dict, List, Tuple
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PRICE_COLUMN, PROJECT_ROOT
from src.data.monitor import MarketQuote
from src.evaluation.tracker import PredictionTracker
from src.models.multi_horizon import MultiHorizonForecaster


@st.cache_data(ttl=120)
def _cached_multi_horizon_forecasts(
    ticker: str,
    exchange: str,
    model_family: str,
    obs_count: int,
    latest_session: str,
    df_obs: pd.DataFrame,
    confidence_level: float = 0.80,
) -> Tuple[Dict[str, Any], bool]:
    """Load (or fit & persist) multi-horizon models and cache predictions across Streamlit reruns."""
    models_dir = PROJECT_ROOT / "models"
    forecaster = MultiHorizonForecaster(model_family=model_family)
    model_loaded = False
    try:
        loaded = MultiHorizonForecaster.load_models(models_dir, ticker)
        if loaded.model_family == model_family:
            forecaster = loaded
            model_loaded = True
    except Exception:
        model_loaded = False

    if not model_loaded:
        forecaster = MultiHorizonForecaster(model_family=model_family)
        forecaster.fit(df_obs)
        forecaster.save_models(models_dir, ticker)

    forecasts = forecaster.predict_all_horizons(
        df_obs, ticker, exchange, confidence_level=confidence_level
    )
    return forecasts, model_loaded


def render_forecasting_tab(
    *,
    selected_exchange: str,
    exchange_cfg: Any,
    available_tickers: List[str],
    selected_ticker: str,
    selected_model_family: str,
    load_market_quotes: Callable[..., List[MarketQuote]],
    load_stock_observations: Callable[..., pd.DataFrame],
    load_predictions_data: Callable[..., pd.DataFrame],
) -> None:
    """Multi-Horizon Forecasting tab for NextOmni Stock dashboard."""
    st.header(f"Multi-Horizon Forecasting Engine: {selected_ticker} ({selected_model_family})")
    df_obs = load_stock_observations(selected_ticker, selected_exchange)

    if df_obs.empty:
        st.warning(f"Please synchronize historical data for {selected_ticker} before generating forecasts.")
    elif PRICE_COLUMN not in df_obs.columns or "session_date" not in df_obs.columns:
        st.error(f"Observation data for {selected_ticker} is missing required columns ('{PRICE_COLUMN}', 'session_date').")
    else:
        try:
            latest_price = float(df_obs.iloc[-1][PRICE_COLUMN])
        except (TypeError, ValueError):
            latest_price = float("nan")
        if not math.isfinite(latest_price) or latest_price <= 0.0:
            st.warning(f"Latest observation price for {selected_ticker} is invalid ({df_obs.iloc[-1][PRICE_COLUMN]}). Please re-sync.")
            return
        latest_date = str(df_obs.iloc[-1]["session_date"])

        try:
            with st.spinner(f"Loading/evaluating Multi-Horizon {selected_model_family} forecasts..."):
                forecasts, model_loaded = _cached_multi_horizon_forecasts(
                    selected_ticker,
                    selected_exchange,
                    selected_model_family,
                    len(df_obs),
                    latest_date,
                    df_obs,
                    confidence_level=0.80,
                )
        except Exception as fc_ex:
            st.error(f"Unable to generate {selected_model_family} forecasts for {selected_ticker}: {fc_ex}")
            return
        if not model_loaded:
            st.success(f"Trained and saved {selected_model_family} model artifacts for {selected_ticker}.")

        st.markdown(f"**Origin Session Date:** `{latest_date}` | **Origin Price:** `{latest_price:.2f} {exchange_cfg.currency}` | **Model:** `{selected_model_family}`")

        # 3 Horizon Cards
        col_h1, col_h5, col_h21 = st.columns(3)
        h1 = forecasts["1_SESSION"]
        h5 = forecasts["5_SESSIONS"]
        h21 = forecasts["21_SESSIONS"]

        with col_h1:
            st.metric(
                label=f"Next Session (P_t+1: {h1['target_session_date']})",
                value=f"{h1['predicted_price']:.2f} {exchange_cfg.currency}",
                delta=f"{h1['expected_return_pct']:+.2f}%",
            )
            prob_1 = h1.get("directional_win_probability", 0.5) * 100.0
            st.caption(f"80% CI: `[{h1['lower_bound']:.2f} – {h1['upper_bound']:.2f}]`")
            st.caption(f"Win Prob: **{prob_1:.1f}%** ({h1.get('conviction_label', 'NEUTRAL')})")

        with col_h5:
            st.metric(
                label=f"5 Sessions Ahead (P_t+5: {h5['target_session_date']})",
                value=f"{h5['predicted_price']:.2f} {exchange_cfg.currency}",
                delta=f"{h5['expected_return_pct']:+.2f}%",
            )
            prob_5 = h5.get("directional_win_probability", 0.5) * 100.0
            st.caption(f"80% CI: `[{h5['lower_bound']:.2f} – {h5['upper_bound']:.2f}]`")
            st.caption(f"Win Prob: **{prob_5:.1f}%** ({h5.get('conviction_label', 'NEUTRAL')})")

        with col_h21:
            st.metric(
                label=f"21 Sessions Ahead (P_t+21: {h21['target_session_date']})",
                value=f"{h21['predicted_price']:.2f} {exchange_cfg.currency}",
                delta=f"{h21['expected_return_pct']:+.2f}%",
            )
            prob_21 = h21.get("directional_win_probability", 0.5) * 100.0
            st.caption(f"80% CI: `[{h21['lower_bound']:.2f} – {h21['upper_bound']:.2f}]`")
            st.caption(f"Win Prob: **{prob_21:.1f}%** ({h21.get('conviction_label', 'NEUTRAL')})")

        st.markdown("---")

        # Forward Projection Chart with Uncertainty Interval Cone
        st.subheader("Forward Price Trajectory & Calibrated Prediction Intervals")
        recent_df = df_obs.tail(40)
        fig_proj = go.Figure()
        # Historical Path
        fig_proj.add_trace(go.Scatter(
            x=recent_df["session_date"],
            y=recent_df[PRICE_COLUMN],
            mode="lines+markers",
            name="Observed Price History",
            line=dict(color="#90CAF9", width=2),
        ))

        # Forward Projection Line and 80% Interval Cone
        proj_dates = [latest_date, h1["target_session_date"], h5["target_session_date"], h21["target_session_date"]]
        proj_prices = [latest_price, h1["predicted_price"], h5["predicted_price"], h21["predicted_price"]]
        upper_prices = [latest_price, h1["upper_bound"], h5["upper_bound"], h21["upper_bound"]]
        lower_prices = [latest_price, h1["lower_bound"], h5["lower_bound"], h21["lower_bound"]]

        # Upper bound line (invisible)
        fig_proj.add_trace(go.Scatter(
            x=proj_dates,
            y=upper_prices,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))

        # Lower bound line with shaded fill to upper
        fig_proj.add_trace(go.Scatter(
            x=proj_dates,
            y=lower_prices,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(255, 214, 0, 0.18)",
            name="80% Prediction Interval",
        ))

        # Forecast centerline
        fig_proj.add_trace(go.Scatter(
            x=proj_dates,
            y=proj_prices,
            mode="lines+markers",
            name=f"Direct Forecast ({selected_model_family})",
            line=dict(color="#FFD600", width=2.5, dash="dash"),
            marker=dict(size=[6, 10, 10, 12], symbol="diamond"),
        ))

        # Cornish-Fisher VaR 95% downside floor
        try:
            from src.analytics.risk import compute_multi_horizon_risk_profile
            risk_summary = compute_multi_horizon_risk_profile(df_obs, horizons=[1, 5, 21])
            if risk_summary:
                v1 = risk_summary.get("1_SESSION", {}).get("var_95_cornish_fisher_pct", 0.0) / 100.0
                v5 = risk_summary.get("5_SESSIONS", {}).get("var_95_cornish_fisher_pct", 0.0) / 100.0
                v21 = risk_summary.get("21_SESSIONS", {}).get("var_95_cornish_fisher_pct", 0.0) / 100.0
                floor_prices = [
                    latest_price,
                    latest_price * (1.0 - v1),
                    latest_price * (1.0 - v5),
                    latest_price * (1.0 - v21),
                ]
                fig_proj.add_trace(go.Scatter(
                    x=proj_dates,
                    y=floor_prices,
                    mode="lines+markers",
                    name="VaR 95% Downside Floor (Cornish-Fisher)",
                    line=dict(color="#FF5252", width=1.8, dash="dot"),
                    marker=dict(size=6, symbol="x"),
                ))
        except Exception:
            pass

        fig_proj.update_layout(
            template="plotly_dark",
            xaxis_title="Trading Session Date",
            yaxis_title=f"Price ({exchange_cfg.currency})",
            margin=dict(l=20, r=20, t=30, b=20),
            hovermode="x unified",
        )
        st.plotly_chart(fig_proj, use_container_width=True)

        # Interactive Signal Attribution Explainer
        with st.expander("🔍 Explainable AI: Quantitative Signal Attribution Breakdown", expanded=False):
            st.markdown(
                "Inspect the local additive drivers contributing to the direct expected return for each horizon. "
                "Green indicates positive bullish contribution; red indicates bearish drag."
            )
            tab_h1, tab_h5, tab_h21 = st.tabs(["Next Session (1D)", "1-Week (5D)", "1-Month (21D)"])
            for tab_obj, h_k in zip([tab_h1, tab_h5, tab_h21], ["1_SESSION", "5_SESSIONS", "21_SESSIONS"]):
                with tab_obj:
                    attrs = forecasts.get(h_k, {}).get("signal_attributions", {})
                    if attrs:
                        sorted_signals = sorted(
                            [(k, v) for k, v in attrs.items() if k != "intercept"],
                            key=lambda x: abs(x[1]),
                            reverse=True,
                        )
                        fig_attr = go.Figure()
                        names = [s[0] for s in sorted_signals]
                        vals = [s[1] * 100.0 for s in sorted_signals]
                        colors = ["#00E676" if v >= 0 else "#FF5252" for v in vals]

                        fig_attr.add_trace(go.Bar(
                            x=vals,
                            y=names,
                            orientation="h",
                            marker=dict(color=colors),
                            text=[f"{v:+.2f}%" for v in vals],
                            textposition="outside",
                        ))
                        fig_attr.update_layout(
                            template="plotly_dark",
                            title=f"Additive Signal Contributions to Expected Return ({h_k})",
                            xaxis_title="Contribution to Expected Return (%)",
                            yaxis=dict(autorange="reversed"),
                            margin=dict(l=120, r=40, t=40, b=30),
                            height=380,
                        )
                        st.plotly_chart(fig_attr, use_container_width=True)
                    else:
                        st.info("Signal attributions not available for this forecast.")

        # Action: Register Forecast in Audit Log
        col_reg, _ = st.columns([2, 4])
        with col_reg:
            if st.button("📝 Register These Forecasts in Audit Log", use_container_width=True):
                try:
                    tracker = PredictionTracker()
                    for h_key, fc in forecasts.items():
                        tracker.record_prediction(
                            ticker=selected_ticker,
                            exchange=selected_exchange,
                            forecast_origin_session=latest_date,
                            origin_price=latest_price,
                            horizon_sessions=fc["horizon_sessions"],
                            target_session_date=fc["target_session_date"],
                            predicted_price=fc["predicted_price"],
                            model_name=f"{selected_model_family.capitalize()}_Direct_{h_key}",
                            model_version="1.0.0",
                            lower_bound=fc.get("lower_bound"),
                            upper_bound=fc.get("upper_bound"),
                            confidence_level=fc.get("confidence_level"),
                        )
                    st.success("All 3 horizon forecasts registered to prediction audit database!")
                    if hasattr(load_predictions_data, "clear"):
                        load_predictions_data.clear()
                except Exception as reg_ex:
                    st.error(f"Failed to register forecasts in audit log: {reg_ex}")

        # Almgren & Chriss (2000) Optimal Execution Schedule
        st.markdown("---")
        st.subheader("⚡ Almgren & Chriss (2000) Optimal Execution Schedule")
        st.caption(
            "Dynamic inventory trajectory minimizing implementation shortfall (permanent & temporary impact) and timing risk."
        )
        from src.analytics.optimal_execution import evaluate_optimal_execution_plan
        with st.expander("⚙️ Execution Parameter Controls & Optimal Schedule", expanded=False):
            col_ex1, col_ex2, col_ex3 = st.columns(3)
            target_shares_input = col_ex1.number_input(
                "Target Shares (positive=Sell, negative=Buy)",
                value=1000.0,
                step=100.0,
                key="ac_shares",
            )
            exec_days_input = col_ex2.slider(
                "Execution Horizon (Sessions)",
                min_value=1,
                max_value=21,
                value=5,
                key="ac_days",
            )
            risk_aversion_input = col_ex3.select_slider(
                "Risk Aversion (λ)",
                options=[0.0, 1e-7, 1e-6, 1e-5, 1e-4],
                value=1e-6,
                format_func=lambda x: "0.0 (TWAP)" if x == 0.0 else f"{x:.1e}",
                key="ac_lambda",
            )

            if len(df_obs) >= 10:
                try:
                    p_col = "adj_close" if "adj_close" in df_obs.columns else "close"
                    plan_rec = evaluate_optimal_execution_plan(
                        ticker=selected_ticker,
                        target_shares=float(target_shares_input),
                        execution_days=int(exec_days_input),
                        risk_aversion_lambda=float(risk_aversion_input),
                        prices=df_obs[p_col],
                        volumes=df_obs["volume"] if "volume" in df_obs.columns else None,
                    )

                    eq1, eq2, eq3, eq4 = st.columns(4)
                    eq1.metric("Order Value", f"${plan_rec.total_market_value:,.0f}", delta=f"{abs(plan_rec.target_shares):,.0f} shs")
                    eq2.metric("Expected Shortfall", f"${plan_rec.expected_total_shortfall_dollars:,.2f}", delta=f"{plan_rec.expected_total_shortfall_bps:.1f} bps")
                    eq3.metric("Execution Half-Life", f"{plan_rec.half_life_days:.2f} Days", delta=f"κ = {plan_rec.urgency_parameter_kappa:.4f}")
                    eq4.metric("Timing Risk (StdDev)", f"${plan_rec.shortfall_std_dev_dollars:,.2f}", delta=f"Vol: {plan_rec.daily_volatility_pct:.2f}%/D")

                    # Trajectory DataFrame table
                    st.dataframe(pd.DataFrame(plan_rec.trajectory_schedule), use_container_width=True)
                    st.caption(f"🛡️ **Optimal Execution Summary:** {plan_rec.summary}")
                    st.caption(f"🛡️ **Execution Audit Digest:** `{plan_rec.signature[:16]}...` (Verified: `{plan_rec.verify_integrity()}`)")
                except Exception as ex:
                    st.info(f"Execution planning deferred: {ex}")
            else:
                st.info("ℹ️ Insufficient price history (minimum 10 sessions) to evaluate optimal execution trajectory.")
