"""Model Performance & Walk-Forward Validation tab."""

import math
from typing import Any, Callable, Dict, List
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PRICE_COLUMN
from src.data.monitor import MarketQuote
from src.models.multi_horizon import MultiHorizonForecaster


@st.cache_data(ttl=120)
def _cached_walk_forward_summary(
    ticker: str,
    model_family: str,
    obs_count: int,
    latest_session: str,
    df_obs: pd.DataFrame,
) -> Dict[str, Any]:
    """Cache walk-forward validation across reruns for the same ticker/model/data snapshot."""
    forecaster = MultiHorizonForecaster(model_family=model_family)
    return forecaster.evaluate_walk_forward_all(df_obs, min_train_sessions=120)


@st.cache_data(ttl=120)
def _cached_feature_importances(
    ticker: str,
    model_family: str,
    obs_count: int,
    latest_session: str,
    df_obs: pd.DataFrame,
) -> Dict[str, Dict[str, float]]:
    """Fit MultiHorizonForecaster once per snapshot and cache all 3 horizons' feature importances."""
    forecaster = MultiHorizonForecaster(model_family=model_family)
    forecaster.fit(df_obs)
    return {
        h_key: forecaster.get_feature_importances(h_key)
        for h_key in ("1_SESSION", "5_SESSIONS", "21_SESSIONS")
    }


@st.cache_data(ttl=120)
def _cached_cpcv_profile(
    ticker: str,
    obs_count: int,
    latest_session: str,
    df_obs: pd.DataFrame,
) -> Any:
    """Cache 15-fold CPCV validation across widget reruns."""
    from src.evaluation.cpcv import evaluate_cpcv_profile

    return evaluate_cpcv_profile(
        ticker=ticker,
        df=df_obs,
        horizon_sessions=1,
        num_groups=6,
        test_groups=2,
        embargo_pct=0.01,
    )


def render_model_performance_tab(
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
    """Model Performance & Walk-Forward Validation tab."""
    st.header(f"Model Performance & Validation: {selected_ticker} ({selected_model_family})")
    st.caption("Chronological expanding-window walk-forward backtest results vs persistence baseline.")

    df_obs = load_stock_observations(selected_ticker, selected_exchange)
    if df_obs.empty:
        st.warning(f"No historical observations available for {selected_ticker}.")
    else:
        latest_session = str(df_obs["session_date"].iloc[-1]) if "session_date" in df_obs.columns else ""
        try:
            with st.spinner(f"Computing Walk-Forward Validation metrics ({selected_model_family})..."):
                validation_summary = _cached_walk_forward_summary(
                    selected_ticker,
                    selected_model_family,
                    len(df_obs),
                    latest_session,
                    df_obs,
                )
        except Exception as wf_ex:
            st.warning(f"Walk-forward validation unavailable for {selected_ticker}: {wf_ex}")
            validation_summary = {}

        # Performance Comparison Table
        if validation_summary:
            st.subheader(f"Walk-Forward Validation Summary ({selected_model_family})")
            val_rows = []
            for h_key, res in validation_summary.items():
                m_m = res["model_metrics"]
                b_m = res["baseline_metrics"]
                val_rows.append({
                    "Horizon": h_key,
                    "Model MAE": f"{m_m['mae']:.4f}",
                    "Baseline MAE": f"{b_m['mae']:.4f}",
                    "MAE Improvement %": f"{res['mae_improvement_pct']:+.2f}%",
                    "Model RMSE": f"{m_m['rmse']:.4f}",
                    "Baseline RMSE": f"{b_m['rmse']:.4f}",
                    "Directional Accuracy": f"{m_m['directional_accuracy_pct']:.2f}%",
                    "Information Ratio": f"{m_m.get('information_ratio', 0.0):.3f}",
                    "Max Error": f"{m_m.get('max_error', 0.0):.4f}",
                    "Folds Evaluated": res["walk_forward_steps"],
                })

            st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

        # Conformal Prediction & Interval Calibration Box
        from src.analytics.calibration import evaluate_interval_calibration
        evaluated_preds = load_predictions_data(status="EVALUATED", ticker=selected_ticker)
        if not evaluated_preds.empty:
            calib_rec = evaluate_interval_calibration(evaluated_preds, confidence_level=0.80)
            if calib_rec.sample_size >= 5:
                st.markdown("---")
                st.subheader("🎯 Prediction Interval Calibration & Winkler Sharpness")
                st.caption("Empirical coverage and sharpness parsimony audit on reconciled out-of-sample predictions.")
                c_col1, c_col2, c_col3, c_col4 = st.columns(4)
                c_col1.metric("Empirical Coverage", f"{calib_rec.empirical_coverage_pct:.1f}%", delta=f"{calib_rec.empirical_coverage_pct - 80.0:+.1f}% vs 80% nominal")
                c_col2.metric("Mean Width", f"{calib_rec.mean_interval_width:.2f}")
                c_col3.metric("Mean Winkler Score", f"{calib_rec.mean_winkler_score:.2f}")
                c_col4.metric("Calibration Status", calib_rec.calibration_status)

            # Probabilistic Quality & CRPS Scorecard
            from src.evaluation.probabilistic import evaluate_probabilistic_forecasts
            prob_rec = evaluate_probabilistic_forecasts(evaluated_preds, nominal_confidence=0.80)
            if prob_rec.sample_size >= 3:
                st.markdown("---")
                st.subheader("📊 Probabilistic Quality & CRPS Scorecard")
                st.caption("Proper scoring rules penalizing predictive dispersion and tail inaccuracy.")
                p_col1, p_col2, p_col3, p_col4 = st.columns(4)
                p_col1.metric("CRPS", f"{prob_rec.mean_crps:.4f}", delta=f"{prob_rec.mean_crps - prob_rec.mean_mae:+.4f} vs MAE")
                p_col2.metric("Pinball 10% (Downside)", f"{prob_rec.mean_pinball_loss_q10:.4f}")
                p_col3.metric("Pinball 50% (Median)", f"{prob_rec.mean_pinball_loss_q50:.4f}")
                p_col4.metric("Pinball 90% (Upside)", f"{prob_rec.mean_pinball_loss_q90:.4f}")
                st.info(f"📊 **Probabilistic Scoring Audit:** {prob_rec.summary}")

        # Burke Ratio, Becker Pain Index & Ulcer Performance Scorecard
        from src.analytics.drawdown_analytics import evaluate_drawdown_profile
        p_dd_col = "adj_close" if "adj_close" in df_obs.columns else "close"
        if len(df_obs) >= 15:
            try:
                dd_rec = evaluate_drawdown_profile(
                    ticker=selected_ticker,
                    prices=df_obs[p_dd_col],
                    risk_free_rate=0.04,
                )
                st.markdown("---")
                st.subheader("🛡️ Path-Dependent Drawdown & Becker Pain Index Scorecard")
                st.caption("Martin (1989) Ulcer Index, Burke (1994) Ratio, and Becker (2001) Pain Index quantifying drawdown severity and recovery duration.")
                dd_col1, dd_col2, dd_col3, dd_col4, dd_col5 = st.columns(5)
                dd_col1.metric("Pain Index", f"{dd_rec.pain_index_pct:.2f}%", delta=f"{dd_rec.max_drawdown_pct:.1f}% MaxDD")
                dd_col2.metric("Pain Ratio", f"{dd_rec.pain_ratio:.2f}", delta="Excess/Pain")
                dd_col3.metric("Burke Ratio", f"{dd_rec.burke_ratio:.2f}", delta="Quadratic Valleys")
                dd_col4.metric("Ulcer Index (UI)", f"{dd_rec.ulcer_index_pct:.2f}%", delta=f"UPI: {dd_rec.ulcer_performance_index:.2f}")
                dd_col5.metric("Longest Under Water", f"{dd_rec.max_drawdown_duration_sessions} sessions", delta=f"{dd_rec.num_discrete_drawdowns} valleys")
                st.info(f"🛡️ **Path Drawdown Profile:** {dd_rec.summary} | **HMAC:** `{dd_rec.signature[:16]}...` (Verified: `{dd_rec.verify_integrity()}`)")
            except Exception as ex:
                st.caption(f"Drawdown scorecard deferred: {ex}")

        # Bailey & López de Prado (2014) Deflated Sharpe Ratio & Overfitting Audit
        from src.evaluation.deflated_sharpe import evaluate_deflated_sharpe_profile
        if len(df_obs) >= 20:
            try:
                p_ret = df_obs[p_dd_col].astype(float).pct_change(fill_method=None).dropna()
                dsr_rec = evaluate_deflated_sharpe_profile(
                    ticker=selected_ticker,
                    returns=p_ret,
                    num_trials=10,
                    benchmark_sharpe_ann=0.0,
                )
                st.markdown("---")
                st.subheader("🎯 Bailey & López de Prado (2014) Deflated Sharpe Ratio")
                st.caption("Multiple testing, non-normality (skew/kurtosis), and backtest overfitting audit against data snooping bias.")
                dsr_c1, dsr_c2, dsr_c3, dsr_c4, dsr_c5 = st.columns(5)
                dsr_c1.metric("Classical Sharpe", f"{dsr_rec.annualized_sharpe_ratio:.2f}", delta=f"Daily: {dsr_rec.daily_sharpe_ratio:.3f}")
                dsr_c2.metric("Probabilistic SR (PSR)", f"{dsr_rec.probabilistic_sharpe_ratio * 100:.1f}%", help="Corrected for skewness and excess kurtosis")
                dsr_c3.metric("Deflated SR (DSR)", f"{dsr_rec.deflated_sharpe_ratio * 100:.1f}%", delta=f"{dsr_rec.overfitting_status}")
                dsr_c4.metric("Overfit Probability", f"{dsr_rec.overfitting_probability_pct:.1f}%", delta="1 - DSR")
                mintr_disp = f"{dsr_rec.min_track_record_sessions:.0f} sessions" if not math.isinf(dsr_rec.min_track_record_sessions) else "Infinite (SR <= 0)"
                dsr_c5.metric("Min Track Record", mintr_disp, delta=f"{dsr_rec.num_trials} trials")

                if dsr_rec.is_statistically_significant:
                    st.success(f"🛡️ **Genuine Alpha Confirmed:** {dsr_rec.summary}")
                else:
                    st.warning(f"⚠️ **Backtest Overfitting Warning:** {dsr_rec.summary}")

                st.caption(f"🛡️ **DSR Audit Digest:** `{dsr_rec.signature[:16]}...` (Verified: `{dsr_rec.verify_integrity()}`)")
            except Exception as dsr_ex:
                st.caption(f"Deflated Sharpe scorecard deferred: {dsr_ex}")

        # Marcos López de Prado (2018) Combinatorial Purged Cross-Validation (CPCV) & PBO
        if len(df_obs) >= 80:
            try:
                cpcv_rec = _cached_cpcv_profile(
                    selected_ticker,
                    len(df_obs),
                    latest_session,
                    df_obs,
                )
                st.markdown("---")
                st.subheader("🔁 Marcos López de Prado (2018) Combinatorial Purged Cross-Validation (CPCV)")
                st.caption("Boundary purging, post-test embargoing, combinatorial multiple OOS paths, and Probability of Backtest Overfitting (PBO).")
                cp_c1, cp_c2, cp_c3, cp_c4, cp_c5 = st.columns(5)
                cp_c1.metric("Combinatorial Folds", f"{cpcv_rec.num_folds} folds", delta=f"{cpcv_rec.num_paths} OOS Paths")
                cp_c2.metric("MAE Outperformance", f"{cpcv_rec.mae_improvement_pct:+.2f}%", delta=f"{cpcv_rec.mean_model_mae:.4f} vs {cpcv_rec.mean_baseline_mae:.4f}")
                cp_c3.metric("Directional Accuracy", f"{cpcv_rec.directional_accuracy_pct:.1f}%")
                cp_c4.metric("OOS Sharpe", f"{cpcv_rec.mean_oos_sharpe_ratio:.2f}", delta=f"[{cpcv_rec.min_oos_sharpe_ratio:.2f}, {cpcv_rec.max_oos_sharpe_ratio:.2f}]")
                cp_c5.metric("PBO Overfit Risk", f"{cpcv_rec.probability_of_backtest_overfitting_pct:.1f}%", delta=cpcv_rec.cpcv_status)

                if cpcv_rec.cpcv_status == "ROBUST_LOW_OVERFITTING":
                    st.success(f"🛡️ **CPCV Low Overfitting Certified:** {cpcv_rec.summary}")
                else:
                    st.warning(f"⚠️ **CPCV Overfitting Notice:** {cpcv_rec.summary}")

                st.caption(f"🛡️ **CPCV Audit Digest:** `{cpcv_rec.signature[:16]}...` (Verified: `{cpcv_rec.verify_integrity()}`)")
            except Exception as cpcv_ex:
                st.caption(f"CPCV validation scorecard deferred: {cpcv_ex}")

        st.markdown("---")


        # Quantitative Feature Importance
        st.subheader(f"Quantitative Feature Signals ({selected_model_family})")
        st.caption("Feature signals learned by direct models across forecasting horizons.")

        horizon_choice = st.selectbox("Select Horizon for Feature Breakdown", options=["1_SESSION", "5_SESSIONS", "21_SESSIONS"])
        try:
            all_coefs = _cached_feature_importances(
                selected_ticker,
                selected_model_family,
                len(df_obs),
                latest_session,
                df_obs,
            )
            coefs = all_coefs.get(horizon_choice, {})
        except Exception as imp_ex:
            st.warning(f"Feature importance breakdown unavailable: {imp_ex}")
            coefs = {}

        if coefs:
            df_coefs = pd.DataFrame([
                {"Feature": k, "Weight": v} for k, v in coefs.items()
            ]).sort_values("Weight", key=abs, ascending=True)

            fig_coef = go.Figure()
            colors = ["#00E676" if w >= 0 else "#FF1744" for w in df_coefs["Weight"]]
            fig_coef.add_trace(go.Bar(
                y=df_coefs["Feature"],
                x=df_coefs["Weight"],
                orientation="h",
                marker=dict(color=colors),
            ))
            fig_coef.update_layout(
                template="plotly_dark",
                xaxis_title="Standardized Feature Weight / Importance",
                yaxis_title="Quantitative Feature Signal",
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_coef, use_container_width=True)
