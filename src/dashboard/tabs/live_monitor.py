"""Live Market Monitor tab for NextOmni Stock dashboard."""

from typing import Any, Callable, List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.monitor import MarketQuote
from src.data.session_status import ExchangeSessionEngine


def render_live_monitor_tab(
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
    """Live Market Monitor tab for NextOmni Stock dashboard."""
    st.header("Real-Time Market Monitoring")
    st.caption("Live quotes, exchange operational states, and data latency badges across NYSE and Bursa Malaysia.")

    # Exchange Operational Status Cards
    col_nyse, col_bursa = st.columns(2)
    with col_nyse:
        nyse_status = ExchangeSessionEngine.get_status("XNYS")
        badge_color = "🟢" if nyse_status.is_open else "🔴"
        st.subheader(f"{badge_color} New York Stock Exchange (XNYS)")
        st.markdown(f"**Operational State:** `{nyse_status.status}`")
        st.markdown(f"**Local Time:** `{nyse_status.local_time}`")
        if nyse_status.is_open and nyse_status.next_close:
            st.info(f"Active Session: Scheduled close at **{nyse_status.next_close}**")
        elif not nyse_status.is_open and nyse_status.next_open:
            st.info(f"Market Closed: Scheduled re-open at **{nyse_status.next_open}**")
        st.caption(nyse_status.details)

    with col_bursa:
        bursa_status = ExchangeSessionEngine.get_status("XKLS")
        badge_color = "🟢" if bursa_status.is_open else ("🟡" if bursa_status.status == "LUNCH_BREAK" else "🔴")
        st.subheader(f"{badge_color} Bursa Malaysia (XKLS)")
        st.markdown(f"**Operational State:** `{bursa_status.status}`")
        st.markdown(f"**Local Time:** `{bursa_status.local_time}`")
        if bursa_status.is_open and bursa_status.next_close:
            st.info(f"Active Session: Scheduled close at **{bursa_status.next_close}**")
        elif bursa_status.status == "LUNCH_BREAK" and bursa_status.next_open:
            st.warning(f"Midday Lunch Break: Afternoon session resumes at **{bursa_status.next_open}**")
        elif not bursa_status.is_open and bursa_status.next_open:
            st.info(f"Market Closed: Scheduled re-open at **{bursa_status.next_open}**")
        st.caption(bursa_status.details)

    st.markdown("---")

    # Refresh controls and quotes table
    col_tbl_header, col_refresh = st.columns([5, 1])
    with col_tbl_header:
        st.subheader("Monitored Securities")
    with col_refresh:
        refresh_clicked = st.button("🔄 Force Refresh", use_container_width=True)

    try:
        if refresh_clicked:
            quotes = load_market_quotes(force_refresh=True)
            st.toast("Quotes refreshed directly from providers!", icon="✅")
        else:
            quotes = load_market_quotes()
    except Exception as q_ex:
        st.error(f"Unable to fetch live market quotes: {q_ex}")
        quotes = []

    records = []
    for q in quotes:
        records.append({
            "Ticker": q.ticker,
            "Exchange": q.exchange,
            "Market": q.exchange_name,
            "Price": f"{q.last_price:.2f} {q.currency}",
            "Change": f"{q.change:+.2f}",
            "Change %": f"{q.pct_change:+.2f}%",
            "Session": q.session_status,
            "Data Latency": q.latency_badge,
            "Cached": "Yes" if q.cached else "No",
            "Provider": q.provider,
            "Operational Detail": q.next_event,
        })

    df_quotes = pd.DataFrame(records)
    st.dataframe(df_quotes, use_container_width=True, hide_index=True)

    st.markdown("---")
    with st.expander("⚡ Cross-Sectional Alpha Universe Screener", expanded=False):
        st.markdown(
            "Scan all synchronized stocks across NYSE and Bursa Malaysia, ranking assets cross-sectionally by expected return, "
            "calibrated directional win probability, Cornish-Fisher 95% downside tail risk, and expected Sharpe ratio."
        )
        col_sc1, col_sc2 = st.columns(2)
        with col_sc1:
            sc_horizon = st.selectbox("Screener Horizon", [1, 5, 21], index=1, format_func=lambda h: f"{h} Session(s)", key="sc_h")
        with col_sc2:
            sc_model = st.selectbox(
                "Screener Model Family",
                ["stacking", "adaptive_ensemble", "ensemble", "linear", "gradient_boosting"],
                index=2,
                key="sc_m",
            )

        if st.button("🔍 Scan & Rank Asset Universe", use_container_width=True):
            with st.spinner("Screening cross-sectional asset universe..."):
                try:
                    from src.analytics.screener import screen_asset_universe
                    sc_results = screen_asset_universe(horizon_sessions=sc_horizon, model_family=sc_model)
                except Exception as sc_ex:
                    st.error(f"Asset universe screening failed: {sc_ex}")
                    sc_results = []
                if sc_results:
                    sc_df = pd.DataFrame([
                        {
                            "Rank": r.rank,
                            "Ticker": r.ticker,
                            "Exchange": r.exchange,
                            "Company": r.company_name,
                            "Price": f"{r.latest_price:.2f} {r.currency}",
                            "Expected Return": f"{r.expected_return_pct:+.2f}%",
                            "Win Prob": f"{r.directional_win_probability * 100:.1f}%",
                            "Conviction": r.conviction_label,
                            "95% CF-VaR": f"-{r.cornish_fisher_var_pct:.2f}%",
                            "Sharpe Score": f"{r.predicted_sharpe:+.2f}",
                        }
                        for r in sc_results
                    ])
                    st.dataframe(sc_df, use_container_width=True, hide_index=True)

                    # Portfolio Optimizer Section
                    if len(sc_results) >= 2:
                        st.markdown("---")
                        st.subheader("💼 Optimal Multi-Asset Portfolio Allocation")
                        st.caption("Analytical Ledoit-Wolf shrinkage covariance estimation with Markowitz long-only optimization.")
                        opt_c1, opt_c2 = st.columns(2)
                        with opt_c1:
                            opt_mode = st.selectbox(
                                "Portfolio Objective Mode",
                                ["max_sharpe", "min_variance", "risk_parity", "equal_weight", "hrp", "cvar_min", "cvar_parity"],
                                format_func=lambda m: {
                                    "max_sharpe": "Maximum Sharpe Ratio",
                                    "min_variance": "Minimum Variance",
                                    "risk_parity": "Equal Risk Contribution (Risk Parity)",
                                    "equal_weight": "Equal Weighting (1/N)",
                                    "hrp": "Hierarchical Risk Parity (HRP)",
                                    "cvar_min": "Minimum Expected Shortfall (CVaR 95%)",
                                    "cvar_parity": "Tail Risk Parity (Equal CVaR Contribution)",
                                }[m],
                                key="opt_mode",
                            )

                        with opt_c2:
                            opt_max_w = st.slider("Max Single-Asset Weight", 0.10, 1.0, 0.40, step=0.05, key="opt_max_w")

                        from src.analytics.portfolio import optimize_alpha_portfolio
                        try:
                            port_rec = optimize_alpha_portfolio(
                                screener_records=sc_results,
                                mode=opt_mode,
                                max_weight=opt_max_w,
                            )
                        except Exception as port_ex:
                            st.info(f"Portfolio optimization deferred: {port_ex}")
                            port_rec = None

                        if port_rec is None:
                            return

                        p_kpi1, p_kpi2, p_kpi3, p_kpi4, p_kpi5 = st.columns(5)
                        p_kpi1.metric("Exp Annual Return", f"{port_rec.expected_annual_return_pct:+.2f}%")
                        p_kpi2.metric("Annualized Volatility", f"{port_rec.annualized_volatility_pct:.2f}%")
                        p_kpi3.metric("Portfolio Sharpe", f"{port_rec.sharpe_ratio:+.2f}")
                        p_kpi4.metric("LW Shrinkage (δ)", f"{port_rec.shrinkage_intensity:.4f}")
                        p_kpi5.metric("95% CVaR (Tail Loss)", f"{port_rec.cvar_95_pct:.2f}%")

                        w_df = pd.DataFrame([
                            {
                                "Ticker": t,
                                "Weight": f"{w * 100:.1f}%",
                                "Risk Contribution": f"{port_rec.risk_contributions_pct.get(t, 0.0):.1f}%",
                            }
                            for t, w in port_rec.weights.items()
                            if w > 0.001
                        ])
                        st.dataframe(w_df, use_container_width=True, hide_index=True)

                        # Asymmetric Lower-Tail Dependence & Joint Crash Fragility
                        st.markdown("---")
                        st.subheader("📉 Asymmetric Lower-Tail Dependence Matrix (λ_L) & Joint Crash Fragility")
                        st.caption(
                            "Empirical quantile co-exceedance and Clayton copula lower-tail dependence (q=5%). "
                            "Measures extreme downside co-crash probability where diversification breaks down."
                        )
                        from src.analytics.copula import evaluate_universe_tail_dependence
                        try:
                            tail_rec = evaluate_universe_tail_dependence(tickers=list(port_rec.weights.keys()), threshold=0.05)
                        except Exception as tail_ex:
                            st.info(f"Tail dependence analysis deferred: {tail_ex}")
                            tail_rec = None
                        if tail_rec is not None and tail_rec.sample_sessions >= 15:
                            tk1, tk2, tk3 = st.columns(3)
                            tk1.metric("Market Joint Crash State", tail_rec.market_joint_crash_regime)
                            p1, p2, val = tail_rec.highest_risk_pair
                            tk2.metric("Highest Co-Crash Pair", f"{p1} & {p2}", delta=f"λ_L = {val * 100:.1f}%")
                            avg_fragility = float(np.mean(list(tail_rec.systemic_fragility_scores.values()))) if tail_rec.systemic_fragility_scores else 0.0
                            tk3.metric("Mean Tail Dependence", f"{avg_fragility * 100:.1f}%")

                            disp_tail = tail_rec.tail_dependence_matrix.copy()
                            if hasattr(disp_tail, "map"):
                                disp_tail = disp_tail.map(lambda v: f"{v * 100:.1f}%")
                            else:
                                disp_tail = disp_tail.applymap(lambda v: f"{v * 100:.1f}%")
                            st.dataframe(disp_tail, use_container_width=True)
                            st.caption(f"🛡️ **Tail Dependence Summary:** {tail_rec.summary}")

                        # Michaud (1998) Resampled Efficiency & Robust Frontier
                        st.markdown("---")
                        st.subheader("🎯 Michaud (1998) Resampled Efficient Frontier")
                        st.caption(
                            "Monte Carlo resampling across estimation uncertainty to eliminate Markowitz 'error maximization'. "
                            "Produces robust, turnover-dampened asset allocations."
                        )
                        from src.analytics.resampled_portfolio import evaluate_resampled_frontier_profile
                        try:
                            resampled_rec = evaluate_resampled_frontier_profile(
                                tickers=list(port_rec.weights.keys()),
                                num_simulations=50,
                                num_frontier_points=12,
                            )
                            rf_c1, rf_c2, rf_c3, rf_c4 = st.columns(4)
                            rf_c1.metric("Resampled Max Sharpe", f"{resampled_rec.resampled_max_sharpe.sharpe_ratio:.3f}")
                            rf_c2.metric("Classical Max Sharpe", f"{resampled_rec.classical_max_sharpe.sharpe_ratio:.3f}")
                            rf_c3.metric("Diversification Gain", f"{resampled_rec.michaud_diversification_gain_pct:+.1f}%")
                            rf_c4.metric("Effective Assets", f"{resampled_rec.resampled_max_sharpe.effective_assets:.2f}")

                            # Dual Frontier Chart
                            c_vols = [p.volatility_ann_pct for p in resampled_rec.classical_frontier]
                            c_rets = [p.expected_return_ann_pct for p in resampled_rec.classical_frontier]
                            r_vols = [p.volatility_ann_pct for p in resampled_rec.resampled_frontier]
                            r_rets = [p.expected_return_ann_pct for p in resampled_rec.resampled_frontier]

                            fig_frontier = go.Figure()
                            fig_frontier.add_trace(go.Scatter(
                                x=c_vols, y=c_rets, mode="lines+markers",
                                name="Classical Markowitz Frontier",
                                line=dict(color="#EF4444", width=2, dash="dash"),
                                marker=dict(size=6),
                            ))
                            fig_frontier.add_trace(go.Scatter(
                                x=r_vols, y=r_rets, mode="lines+markers",
                                name="Michaud Resampled Frontier",
                                line=dict(color="#10B981", width=3),
                                marker=dict(size=7),
                            ))
                            fig_frontier.add_trace(go.Scatter(
                                x=[resampled_rec.resampled_max_sharpe.volatility_ann_pct],
                                y=[resampled_rec.resampled_max_sharpe.expected_return_ann_pct],
                                mode="markers+text",
                                name="Resampled Max Sharpe",
                                text=["Resampled Max Sharpe"],
                                textposition="top left",
                                marker=dict(color="#3B82F6", size=12, symbol="star"),
                            ))
                            fig_frontier.update_layout(
                                title="Classical Markowitz vs. Michaud Resampled Efficient Frontier",
                                xaxis_title="Annualized Volatility (%)",
                                yaxis_title="Expected Annual Return (%)",
                                template="plotly_dark",
                                height=380,
                                margin=dict(l=40, r=40, t=40, b=40),
                            )
                            st.plotly_chart(fig_frontier, use_container_width=True)
                            st.caption(f"🛡️ **Resampled Robustness Summary:** {resampled_rec.summary}")
                        except Exception as ex:
                            st.info(f"Resampled frontier profile deferred: {ex}")

                        # Marchenko-Pastur (1967) Random Matrix Theory Covariance Denoising
                        st.markdown("---")
                        st.subheader("🔬 Marchenko-Pastur (1967) RMT Covariance Denoising")
                        st.caption(
                            "Random Matrix Theory spectral filtering to eliminate in-sample noise eigenvalues "
                            "and dramatically stabilize multi-asset covariance matrices (López de Prado, 2018)."
                        )
                        try:
                            from src.analytics.rmt_denoiser import evaluate_rmt_denoising_profile
                            rmt_rec, raw_cov_df, denoised_cov_df = evaluate_rmt_denoising_profile(
                                tickers=list(port_rec.weights.keys()),
                                lookback_sessions=252,
                            )
                            rmt_c1, rmt_c2, rmt_c3, rmt_c4 = st.columns(4)
                            rmt_c1.metric("Signal Modes", f"{rmt_rec.num_signal_eigenvalues} / {rmt_rec.num_assets}", help="Eigenvalues exceeding Marchenko-Pastur Lambda+")
                            rmt_c2.metric("Signal Variance", f"{rmt_rec.signal_variance_ratio_pct:.1f}%")
                            rmt_c3.metric("Noise Ceiling (λ+)", f"{rmt_rec.noise_cutoff_lambda_plus:.3f}")
                            rmt_c4.metric("Condition Impr.", f"{rmt_rec.condition_number_improvement_ratio:.1f}x", delta=f"{rmt_rec.condition_number_raw:.1f} → {rmt_rec.condition_number_denoised:.1f}")

                            st.caption(f"🛡️ **RMT Stability Summary:** {rmt_rec.summary}")
                        except Exception as rmt_ex:
                            st.info(f"RMT covariance denoising deferred: {rmt_ex}")

                        # Black-Litterman (1992) Bayesian Portfolio Optimization & Machine Learning View Integration
                        st.markdown("---")
                        st.subheader("⚖️ Black-Litterman (1992) Bayesian Portfolio Optimization")
                        st.caption(
                            "Combines CAPM implied equilibrium market priors with active quantitative/model views. "
                            "Resolves Markowitz extreme corner solutions and yields stable, robust asset allocations."
                        )
                        try:
                            from src.analytics.black_litterman import evaluate_black_litterman_portfolio
                            bl_rec = evaluate_black_litterman_portfolio(
                                universe=list(port_rec.weights.keys()),
                                tau=0.05,
                                risk_aversion_delta=2.5,
                                lookback_window=120,
                                denoise_cov=True,
                            )
                            bl_c1, bl_c2, bl_c3, bl_c4 = st.columns(4)
                            bl_c1.metric("Posterior Return", f"{bl_rec.expected_portfolio_return_ann_pct:+.2f}% Ann", delta=f"{bl_rec.expected_portfolio_return_ann_pct - bl_rec.prior_market_return_ann_pct:+.2f}% vs CAPM")
                            bl_c2.metric("Posterior Volatility", f"{bl_rec.expected_portfolio_vol_ann_pct:.2f}% Ann")
                            bl_c3.metric("Posterior Sharpe", f"{bl_rec.sharpe_ratio:+.2f}")
                            bl_c4.metric("RMT Covariance", "Denoised" if bl_rec.is_rmt_denoised else "Standard", help="Marchenko-Pastur spectral filtering applied")

                            # Allocation comparison table
                            bl_alloc_df = pd.DataFrame([
                                {
                                    "Ticker": a["ticker"],
                                    "Market Wgt": f"{a['market_weight'] * 100:.1f}%",
                                    "Prior Ret (Π)": f"{a['prior_return_ann_pct']:+.2f}%",
                                    "Posterior Ret (μ)": f"{a['posterior_return_ann_pct']:+.2f}%",
                                    "BL Optimal Wgt": f"{a['optimal_weight'] * 100:.1f}%",
                                    "Shift (Δw)": f"{a['weight_shift'] * 100:+.1f}%",
                                }
                                for a in bl_rec.allocations
                            ])
                            st.dataframe(bl_alloc_df, use_container_width=True, hide_index=True)
                            st.caption(f"🛡️ **Black-Litterman Summary:** {bl_rec.summary}")
                        except Exception as bl_ex:
                            st.info(f"Black-Litterman portfolio optimization deferred: {bl_ex}")

                        # Fama & MacBeth (1973) Two-Pass Cross-Sectional Asset Pricing Engine
                        st.markdown("---")
                        st.subheader("🏛️ Fama & MacBeth (1973) Two-Pass Cross-Sectional Asset Pricing")
                        st.caption(
                            "Two-pass cross-sectional regression across universe assets to test multi-factor pricing "
                            "and estimate factor risk premia (λ_k) with Shanken (1992) errors-in-variables corrections."
                        )
                        if len(port_rec.weights.keys()) >= 4:
                            try:
                                from src.analytics.fama_macbeth import evaluate_fama_macbeth_profile
                                fm_rec = evaluate_fama_macbeth_profile(
                                    universe=list(port_rec.weights.keys()),
                                    benchmark_ticker="SPY",
                                    lookback_window=120,
                                )
                                fm_c1, fm_c2, fm_c3, fm_c4 = st.columns(4)
                                fm_c1.metric("Cross-Sectional R²", f"{fm_rec.cross_sectional_r_squared * 100:.1f}%")
                                fm_c2.metric("Pricing RMSE", f"{fm_rec.pricing_error_rmse_ann_pct:.2f}% Ann", help="Root mean square unexplained pricing error alpha")
                                status_badge = "❌ Rejected" if fm_rec.is_model_rejected_5pct else "✅ Supported"
                                fm_c3.metric("Model Status", status_badge, help="Wald test of joint pricing error significance")
                                n_sig = sum(1 for p in fm_rec.factor_premia if p["is_significant_5pct"])
                                fm_c4.metric("Priced Factors", f"{n_sig} / {len(fm_rec.factor_premia)}", help="Factors with Shanken p < 0.05")

                                # Factor risk premia table
                                fm_df = pd.DataFrame([
                                    {
                                        "Factor": p["factor_name"],
                                        "Risk Premium (λ)": f"{p['risk_premium_ann_pct']:+.2f}%/yr",
                                        "t-Stat (FM)": f"{p['t_stat_fm']:+.2f}",
                                        "t-Stat (Shanken)": f"{p['t_stat_shanken']:+.2f}",
                                        "p-Value": f"{p['p_value_shanken']:.4f}",
                                        "Priced (5%)": "YES" if p["is_significant_5pct"] else "no",
                                    }
                                    for p in fm_rec.factor_premia
                                ])
                                st.dataframe(fm_df, use_container_width=True, hide_index=True)
                                st.caption(f"🛡️ **Fama-MacBeth Summary:** {fm_rec.summary}")
                            except Exception as fm_ex:
                                st.info(f"Fama-MacBeth cross-sectional asset pricing deferred: {fm_ex}")
                else:
                    st.info("No synchronized assets with sufficient observation history found. Synchronize tickers first.")
