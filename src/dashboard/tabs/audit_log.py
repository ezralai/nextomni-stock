"""Prediction Audit Log tab for NextOmni Stock dashboard."""

from typing import Any, Callable, List
import pandas as pd
import streamlit as st

from src.data.monitor import MarketQuote


@st.cache_data(ttl=30)
def _cached_system_health_audit():
    """Cache system health audit for 30s to avoid full DB/HMAC scans on every widget rerun."""
    from src.security.health import run_system_health_audit
    return run_system_health_audit()


def render_audit_log_tab(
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
    """Prediction Audit Log tab for NextOmni Stock dashboard."""
    st.header("Prediction Audit Log & Evaluation")
    st.caption("Auditable tracking finite state machine reconciling predictions with actual settlement prices.")

    # Cryptographic Audit Verification & Database Backup Box
    with st.expander("🛡️ Unified Cryptographic Security & Health Pre-Flight Audit", expanded=True):
        from src.data.db import backup_database

        health_rec = _cached_system_health_audit()

        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        col_h1.metric("Database B-Trees", health_rec.database_integrity)
        col_h2.metric("Foreign Keys", health_rec.foreign_keys_integrity)
        col_h3.metric("Prediction Audit", health_rec.prediction_audit)
        col_h4.metric("Model Signatures", health_rec.model_signatures)

        if health_rec.is_healthy:
            st.success(f"🔒 High Assurance Security Seal: {health_rec.summary}")
        else:
            st.error(f"⚠️ Security Health Alert: {health_rec.summary}")

        from src.data.rate_limiter import get_quota_tracker
        tracker_td = get_quota_tracker("TwelveData")
        q_tel = tracker_td.get_telemetry()
        st.markdown(
            f"**Provider Rate Limiter Telemetry (Twelve Data):** "
            f"Requests (Last 60s): `{q_tel.requests_last_minute}/{q_tel.max_requests_per_minute}` | "
            f"Quota Remaining: `{q_tel.quota_remaining}` | "
            f"Total Invocations: `{q_tel.total_requests}` | "
            f"Failover Count: `{q_tel.failover_count}`"
        )

        col_bk1, col_bk2 = st.columns(2)
        with col_bk1:
            if st.button("📦 Create Atomic Database Backup", use_container_width=True):
                with st.spinner("Executing non-blocking online SQLite backup..."):
                    try:
                        bk_path = backup_database()
                        st.cache_data.clear()
                        st.success(f"Snapshot created: `{bk_path.name}` ({bk_path.stat().st_size} bytes)")
                    except Exception as exc:
                        st.error(f"Database backup failed: {exc}")
        with col_bk2:
            if st.button("🧹 Vacuum Database & Compact Storage", use_container_width=True):
                with st.spinner("Defragmenting B-trees and reclaiming disk pages..."):
                    try:
                        from src.data.db import vacuum_database
                        v_res = vacuum_database()
                        st.cache_data.clear()
                        st.success(f"Compacted! Reclaimed {v_res['bytes_reclaimed']} bytes. Integrity: {v_res['integrity']}.")
                    except Exception as exc:
                        st.error(f"Database vacuum failed: {exc}")

    # Action: Reconcile Pending Button
    col_act, col_filter = st.columns([2, 3])
    with col_act:
        if st.button("⚖️ Run Session-Aware Reconciliation Daemon", use_container_width=True):
            with st.spinner("Checking closed exchange sessions and reconciling prices..."):
                try:
                    from src.evaluation.daemon import EvaluationDaemon
                    daemon = EvaluationDaemon()
                    res = daemon.run_once()
                    st.cache_data.clear()
                    m = res["reconciliation_metrics"]
                    st.toast(
                        f"Reconciliation complete: {m.get('evaluated', 0)} evaluated, {m.get('awaiting', 0)} awaiting, {m.get('pending', 0)} pending future.",
                        icon="⚖️"
                    )
                except Exception as exc:
                    st.error(f"Reconciliation daemon failed: {exc}")

    with col_filter:
        status_filter = st.selectbox(
            "Filter by Lifecycle Status",
            options=["ALL", "EVALUATED", "AWAITING_ACTUAL", "PENDING", "FAILED"],
        )

    # Load Predictions Table
    df_preds = load_predictions_data(
        status=None if status_filter == "ALL" else status_filter,
        ticker=None,
    )

    if df_preds.empty:
        st.info("No predictions recorded yet. Generate and register forecasts in the 'Multi-Horizon Forecasts' tab.")
    else:
        # KPI Metric Summary
        total_count = len(df_preds)
        eval_count = (df_preds["status"] == "EVALUATED").sum()
        await_count = (df_preds["status"] == "AWAITING_ACTUAL").sum()
        pend_count = (df_preds["status"] == "PENDING").sum()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Predictions", total_count)
        k2.metric("Evaluated", int(eval_count))
        k3.metric("Awaiting Settlement", int(await_count))
        k4.metric("Pending Future Sessions", int(pend_count))

        # Information Coefficient & Alpha Decay Diagnostic Box
        evaluated_subset = df_preds[df_preds["status"] == "EVALUATED"]
        if not evaluated_subset.empty:
            with st.expander("📈 Rolling Information Coefficient (IC) & Alpha Decay Monitor", expanded=False):
                from src.analytics.drift import calculate_information_coefficient_drift
                ic_receipt = calculate_information_coefficient_drift(evaluated_subset)

                ic_col1, ic_col2, ic_col3, ic_col4 = st.columns(4)
                ic_col1.metric("Mean Rank IC (Spearman)", f"{ic_receipt.mean_rank_ic:+.4f}")
                ic_col2.metric("Trailing Rank IC", f"{ic_receipt.trailing_rank_ic:+.4f}")
                ic_col3.metric("Information Ratio (IR)", f"{ic_receipt.information_ratio:+.2f}")
                ic_col4.metric("Alpha State", ic_receipt.decay_status)

                if ic_receipt.is_decaying:
                    st.warning(f"⚠️ {ic_receipt.decay_warning}")
                else:
                    st.success(f"✅ Forecasting skill stable across {ic_receipt.sample_size} evaluated predictions (t-stat: {ic_receipt.t_statistic:+.2f}).")

        # Format Display Table
        disp_df = df_preds.copy()
        disp_df["predicted_price"] = disp_df["predicted_price"].apply(lambda v: f"{float(v):.2f}")
        disp_df["actual_price"] = disp_df["actual_price"].apply(
            lambda v: f"{float(v):.2f}" if pd.notna(v) else "Pending"
        )
        disp_df["percentage_error"] = disp_df["percentage_error"].apply(
            lambda v: f"{float(v):.2f}%" if pd.notna(v) else "-"
        )
        disp_df["direction_correct"] = disp_df["direction_correct"].apply(
            lambda v: "✓ Correct" if pd.notna(v) and bool(v) else ("✗ Incorrect" if pd.notna(v) else "-")
        )

        cols_to_show = [
            "ticker", "exchange", "model_name", "horizon_sessions",
            "forecast_origin_session", "target_session_date",
            "predicted_price", "lower_bound", "upper_bound", "confidence_level",
            "actual_price", "percentage_error", "direction_correct", "status"
        ]
        st.dataframe(
            disp_df[[c for c in cols_to_show if c in disp_df.columns]],
            use_container_width=True,
            hide_index=True,
        )
