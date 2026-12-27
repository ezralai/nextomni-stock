"""Cross-market, volatility, structural-break, and extreme-risk CLI commands for NextOmni Stock.

Extracted from src/cli.py to keep market-risk and pairs/causality CLI orchestration
modular while maintaining 100% backward compatibility via re-exports in src/cli.py.
"""

import argparse
import json
import math

from src.security.validators import validate_exchange, validate_ticker


def lead_lag_command(args: argparse.Namespace) -> None:
    """Evaluate cross-market lead-lag Granger causality between two equities."""
    from src.analytics.causality import evaluate_granger_causality
    from src.config import PRICE_COLUMN
    from src.data.db import get_observations

    source_ticker = validate_ticker(args.source)
    target_ticker = validate_ticker(args.target)
    max_lag = int(args.max_lag) if getattr(args, "max_lag", None) else 5

    df_src = get_observations(source_ticker)
    df_tgt = get_observations(target_ticker)

    if df_src.empty or df_tgt.empty:
        print(f"\nError: Insufficient data for {source_ticker} or {target_ticker}. Please synchronize both first.\n")
        return

    clean_src = df_src.sort_values("session_date").drop_duplicates(subset=["session_date"])
    clean_tgt = df_tgt.sort_values("session_date").drop_duplicates(subset=["session_date"])

    ret_src = clean_src[PRICE_COLUMN].astype(float).pct_change(fill_method=None).dropna()
    ret_src.index = clean_src["session_date"].iloc[1:]

    ret_tgt = clean_tgt[PRICE_COLUMN].astype(float).pct_change(fill_method=None).dropna()
    ret_tgt.index = clean_tgt["session_date"].iloc[1:]

    receipt = evaluate_granger_causality(
        source_series=ret_src,
        target_series=ret_tgt,
        max_lag=max_lag,
        source_ticker=source_ticker,
        target_ticker=target_ticker,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 70)
    print("  NextOmni Stock: Cross-Market Lead-Lag Granger Causality Test")
    print("=" * 70)
    print(f"  Source (Leading Hypothesis): {receipt.source_ticker}")
    print(f"  Target (Lagging Hypothesis): {receipt.target_ticker}")
    print(f"  Aligned Sample Size:         {receipt.sample_size} sessions")
    print(f"  Optimal Evaluated Lag:       {receipt.optimal_lag} session(s)")
    print(f"  Fisher-Snedecor F-Statistic: {receipt.f_statistic:>7.4f}")
    print(f"  Granger Causality p-Value:   {receipt.p_value:>7.4f}")
    print(f"  Unrestricted R-Squared:      {receipt.r_squared_unrestricted:>7.4f}")
    print(f"  Restricted (AR) R-Squared:   {receipt.r_squared_restricted:>7.4f}")
    print(f"  Causality Verdict:           {'CAUSAL (PASS, p < 0.05)' if receipt.is_causal else 'NOT SIGNIFICANT (FAIL)'}")
    print(f"  Summary:                     {receipt.summary}")
    print("=" * 70 + "\n")


def cointegrate_command(args: argparse.Namespace) -> None:
    """Evaluate Engle-Granger cointegration and mean-reversion spread dynamics between two assets."""
    from src.analytics.causality import evaluate_engle_granger_cointegration
    from src.config import PRICE_COLUMN
    from src.data.db import get_observations

    ticker1 = validate_ticker(args.ticker1)
    ticker2 = validate_ticker(args.ticker2)

    df1 = get_observations(ticker1)
    df2 = get_observations(ticker2)

    if df1.empty or df2.empty:
        print(f"\nError: Insufficient data for {ticker1} or {ticker2}. Please synchronize both first.\n")
        return

    clean_1 = df1.sort_values("session_date").drop_duplicates(subset=["session_date"])
    clean_2 = df2.sort_values("session_date").drop_duplicates(subset=["session_date"])

    p1 = clean_1.set_index("session_date")[PRICE_COLUMN].astype(float)
    p2 = clean_2.set_index("session_date")[PRICE_COLUMN].astype(float)

    receipt = evaluate_engle_granger_cointegration(p1, p2, ticker_1=ticker1, ticker_2=ticker2)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 75)
    print("  NextOmni Stock: Engle-Granger Cointegration & Mean-Reversion Engine")
    print("=" * 75)
    print(f"  Asset 1 (Dependent):       {receipt.ticker_1}")
    print(f"  Asset 2 (Independent):     {receipt.ticker_2}")
    print(f"  Aligned Sample Size:       {receipt.sample_size} sessions")
    print(f"  Hedge Ratio (Beta):        {receipt.hedge_ratio_beta:>7.4f}")
    print(f"  Intercept (Alpha):         {receipt.intercept_alpha:>7.4f}")
    print(f"  ADF Spread t-Statistic:    {receipt.adf_statistic:>7.4f}")
    print(f"  Engle-Granger 5% Critical: {receipt.critical_values['5%']:>7.2f}")
    print(f"  p-Value (Approx):          {receipt.p_value_approx:>7.4f}")
    print(f"  Cointegration Status:      {'COINTEGRATED (PASS)' if receipt.is_cointegrated else 'NOT COINTEGRATED (FAIL)'}")
    print(f"  Mean-Reversion Half-Life:  {receipt.half_life_sessions:.1f} sessions")
    print(f"  Current Spread Value:      {receipt.current_spread:>+7.4f}")
    print(f"  Current Spread Z-Score:    {receipt.current_spread_zscore:>+7.2f} sigma")
    print(f"  Summary:                   {receipt.summary}")
    print("=" * 75 + "\n")


def volatility_report_command(args: argparse.Namespace) -> None:
    """Evaluate multi-estimator realized volatility and extreme value diagnostics."""
    from src.analytics.volatility import evaluate_volatility_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(args.window) if getattr(args, "window", None) else 20

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observations found for {ticker}. Please synchronize data first.\n")
        return

    receipt = evaluate_volatility_profile(df_obs, ticker=ticker, window=window)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 75)
    print("  NextOmni Stock: Multi-Estimator Realized Volatility Diagnostics")
    print("=" * 75)
    print(f"  Ticker Symbol:             {receipt.ticker}")
    print(f"  Sample Size:               {receipt.sample_sessions} sessions")
    print(f"  Estimation Window:         {receipt.window} sessions")
    print("-" * 75)
    print(f"  Close-to-Close (Standard): {receipt.close_to_close_ann_pct:>6.2f}% ann.  (Efficiency:  1.0x baseline)")
    print(f"  Parkinson (1980 High-Low): {receipt.parkinson_ann_pct:>6.2f}% ann.  (Efficiency: ~5.2x baseline)")
    print(f"  Garman-Klass (1980 OHLC):  {receipt.garman_klass_ann_pct:>6.2f}% ann.  (Efficiency: ~7.4x baseline)")
    print(f"  Rogers-Satchell (1991):    {receipt.rogers_satchell_ann_pct:>6.2f}% ann.  (Drift-independent)")
    print(f"  Yang-Zhang (2000 Optimal): {receipt.yang_zhang_ann_pct:>6.2f}% ann.  (Efficiency: ~14.0x baseline)")
    print(f"  RiskMetrics EWMA (λ=0.94): {receipt.ewma_ann_pct:>6.2f}% ann.  (Exponential clustering)")
    print("-" * 75)
    print(f"  Volatility Ratio (YZ / CC):{receipt.volatility_ratio_yz_cc:>7.3f}")
    print(f"  Regime Classification:     {receipt.regime_signal}")
    if receipt.term_structure_yang_zhang:
        ts_str = ", ".join(f"{k}: {v:.1f}%" for k, v in receipt.term_structure_yang_zhang.items())
        print(f"  Term Structure (YZ):       {ts_str}")
    print("=" * 75 + "\n")


def changepoint_detect_command(args: argparse.Namespace) -> None:
    """Detect structural breaks and regime change points using Bayesian Online Change-Point Detection."""
    from src.analytics.changepoints import detect_bayesian_changepoints
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    hazard = int(args.hazard) if getattr(args, "hazard", None) else 100

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observations found for {ticker}. Please synchronize data first.\n")
        return

    receipt = detect_bayesian_changepoints(df_obs, ticker=ticker, hazard_lambda=hazard)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 75)
    print("  NextOmni Stock: Bayesian Online Change-Point & Structural Break Audit")
    print("=" * 75)
    print(f"  Ticker Symbol:             {receipt.ticker}")
    print(f"  Sample Size:               {receipt.sample_sessions} sessions")
    print(f"  Hazard Timescale (λ):      {receipt.hazard_lambda} sessions")
    print("-" * 75)
    print(f"  Current Run-Length:        {receipt.current_run_length} sessions since last break")
    print(f"  Change-Point Probability:  {receipt.current_change_point_prob * 100:>6.2f}%")
    print(f"  Regime Stability Status:   {receipt.regime_stability_status}")
    if receipt.detected_break_dates:
        breaks_str = ", ".join(receipt.detected_break_dates[-5:])
        print(f"  Recent Structural Breaks:  {breaks_str}")
    print("-" * 75)
    print(f"  Summary: {receipt.summary}")
    print("=" * 75 + "\n")


def tail_dependence_command(args: argparse.Namespace) -> None:
    """Evaluate multi-asset asymmetric lower-tail dependence and joint crash fragility."""
    from src.analytics.copula import evaluate_universe_tail_dependence

    exchange = validate_exchange(args.exchange) if getattr(args, "exchange", None) else None
    threshold = float(args.threshold) if getattr(args, "threshold", None) else 0.05

    receipt = evaluate_universe_tail_dependence(exchange=exchange, threshold=threshold)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Asymmetric Lower-Tail Dependence & Joint Crash Fragility")
    print("=" * 80)
    print(f"  Assets Evaluated:          {len(receipt.tickers)} securities ({', '.join(receipt.tickers)})")
    print(f"  Overlapping Sessions:      {receipt.sample_sessions} sessions")
    print(f"  Tail Quantile Cutoff (q):  {receipt.tail_threshold * 100:.1f}% extreme tail")
    print("-" * 80)
    print(f"  Market Joint Crash Regime: {receipt.market_joint_crash_regime}")
    p1, p2, val = receipt.highest_risk_pair
    print(f"  Highest Co-Crash Pair:     {p1} & {p2} (λ_L = {val * 100:.1f}%)")
    print("-" * 80)
    print("  Systemic Joint Fragility Scores (Mean Off-Diagonal Co-Crash Risk):")
    for t, score in receipt.systemic_fragility_scores.items():
        print(f"    - {t:<10}: {score * 100:>5.1f}%")
    print("-" * 80)
    print("  Lower-Tail Dependence Matrix (λ_L):")
    header = "  " + f"{'':<8}" + "".join(f"{t:>10}" for t in receipt.tickers)
    print(header)
    for t1 in receipt.tickers:
        row_str = "  " + f"{t1:<8}" + "".join(f"{receipt.tail_dependence_matrix.loc[t1, t2] * 100:>9.1f}%" for t2 in receipt.tickers)
        print(row_str)
    print("-" * 80)
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def factor_attribution_command(args: argparse.Namespace) -> None:
    """Evaluate multi-factor risk attribution and style factor exposures."""
    from src.analytics.factor_attribution import evaluate_factor_attribution

    ticker = validate_ticker(args.ticker)
    exchange = validate_exchange(args.exchange) if getattr(args, "exchange", None) else "XNYS"

    receipt = evaluate_factor_attribution(ticker=ticker, exchange=exchange)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Multi-Factor Risk Attribution & Style Exposure Engine")
    print("=" * 80)
    print(f"  Security / Ticker:         {receipt.ticker} ({receipt.exchange})")
    print(f"  Sample History:            {receipt.sample_sessions} aligned sessions")
    print(f"  Regression Fit (R²):       {receipt.r_squared * 100:.1f}% (Adj R²: {receipt.adj_r_squared * 100:.1f}%)")
    print(f"  Annualized Alpha (α):      {receipt.annualized_alpha_pct:+.2f}% (t={receipt.alpha_t_stat:.2f}, p={receipt.alpha_p_value:.3f})")
    print("-" * 80)
    print("  Euler Variance Decomposition:")
    sys_vol = receipt.total_volatility_ann_pct * math.sqrt(receipt.systemic_risk_share_pct / 100.0) if receipt.total_volatility_ann_pct > 0 else 0.0
    print(f"    - Systematic Factor Risk: {receipt.systemic_risk_share_pct:>5.1f}% (Ann Vol: {sys_vol:.1f}%)")
    print(f"    - Idiosyncratic Specific: {receipt.specific_risk_share_pct:>5.1f}% (Ann Vol: {receipt.idiosyncratic_volatility_ann_pct:.1f}%)")
    print(f"    - Total Asset Volatility: {receipt.total_volatility_ann_pct:>5.1f}% annualized")
    print("-" * 80)
    print("  Style Factor Loadings (Newey-West HAC Robust Estimator):")
    header = f"    {'Factor':<10} {'Beta (β)':>10} {'t-stat':>10} {'p-value':>10} {'% Risk Contrib':>16}"
    print(header)
    print("    " + "-" * 60)
    for f, beta in receipt.factor_betas.items():
        t_stat = receipt.factor_t_stats.get(f, 0.0)
        p_val = receipt.factor_p_values.get(f, 1.0)
        p_pct = receipt.factor_risk_contributions_pct.get(f, 0.0)
        print(f"    {f:<10} {beta:>10.4f} {t_stat:>10.2f} {p_val:>10.3f} {p_pct:>15.1f}%")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):       {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def momentum_crash_report_command(args: argparse.Namespace) -> None:
    """Evaluate Barroso & Santa-Clara risk-managed momentum and Daniel & Moskowitz crash hazard."""
    from src.analytics.risk_managed_momentum import evaluate_momentum_risk_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    target_vol = float(args.target_vol) if getattr(args, "target_vol", None) else 0.12
    max_leverage = float(args.max_leverage) if getattr(args, "max_leverage", None) else 2.0

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    receipt = evaluate_momentum_risk_profile(
        df=df_obs,
        ticker=ticker,
        target_vol=target_vol,
        max_leverage=max_leverage,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Risk-Managed Momentum & Crash-Risk Dampened Trend Engine")
    print("=" * 80)
    print(f"  Security / Ticker:         {receipt.ticker}")
    print(f"  Sample History:            {receipt.sample_sessions} sessions")
    print(f"  Target Volatility (σ*):    {receipt.target_volatility_pct:.1f}% annualized")
    print(f"  Max Leverage Cap:          {receipt.max_leverage:.2f}x")
    print(f"  Current Dynamic Leverage:  {receipt.current_leverage_weight:.2f}x")
    print("-" * 80)
    print(f"  Crash Hazard Probability:  {receipt.current_crash_hazard_pct:.1f}%")
    print(f"  Crash Risk State:          {receipt.crash_risk_regime}")
    print("-" * 80)
    print("  Comparative Strategy Performance (Barroso & Santa-Clara 2015):")
    print(f"    {'Metric':<26} {'Unmanaged Momentum':>20} {'Risk-Managed (RMM)':>20}")
    print("    " + "-" * 68)
    print(f"    {'Annualized Return':<26} {receipt.raw_momentum_ann_return_pct:>+19.2f}% {receipt.rmm_ann_return_pct:>+19.2f}%")
    print(f"    {'Annualized Volatility':<26} {receipt.raw_momentum_volatility_pct:>19.2f}% {receipt.rmm_volatility_pct:>19.2f}%")
    print(f"    {'Sharpe Ratio (Rf=4%)':<26} {receipt.raw_momentum_sharpe:>+19.2f} {receipt.rmm_sharpe:>+19.2f}")
    print(f"    {'Max Drawdown':<26} {receipt.raw_momentum_max_drawdown_pct:>19.2f}% {receipt.rmm_max_drawdown_pct:>19.2f}%")
    print(f"    {'Return Skewness':<26} {receipt.raw_momentum_skewness:>+19.2f} {receipt.rmm_skewness:>+19.2f}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):       {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def kalman_spread_command(args: argparse.Namespace) -> None:
    """Evaluate Online Kalman Filter dynamic hedge ratio and adaptive spread tracking."""
    from src.analytics.kalman import evaluate_kalman_pairs_profile
    from src.data.db import get_observations

    y_ticker = validate_ticker(args.y_ticker)
    x_ticker = validate_ticker(args.x_ticker)
    delta = float(args.delta) if getattr(args, "delta", None) else 1e-4

    df_y = get_observations(y_ticker)
    df_x = get_observations(x_ticker)

    if df_y.empty or df_x.empty:
        missing = y_ticker if df_y.empty else x_ticker
        print(f"\nError: No observation history found for {missing}. Please synchronize first.\n")
        return

    receipt = evaluate_kalman_pairs_profile(
        y_ticker=y_ticker,
        x_ticker=x_ticker,
        df_y=df_y,
        df_x=df_x,
        delta=delta,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Online Kalman Filter Dynamic Hedge Ratio & Spread Tracker")
    print("=" * 80)
    print(f"  Paired Assets:                Y={receipt.y_ticker} vs X={receipt.x_ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} aligned sessions")
    print(f"  Process Noise (delta):        {receipt.delta_process_noise:.1e}")
    print("-" * 80)
    print(f"  Latest State Intercept (alpha_t):   {receipt.latest_alpha:>+10.4f}")
    print(f"  Latest Dynamic Hedge Ratio (beta_t):{receipt.latest_beta:>10.4f}")
    print(f"  Static Benchmark OLS Beta:          {receipt.ols_static_beta:>10.4f}")
    print(f"  Hedge Ratio Parameter Drift:        {receipt.beta_drift_pct:>+9.2f}% vs static OLS")
    print("-" * 80)
    print(f"  Current Spread (e_t):               {receipt.latest_spread:>+10.4f}")
    print(f"  Adaptive Spread Volatility:         {receipt.latest_spread_std:>10.4f}")
    print(f"  Spread Z-Score:                     {receipt.latest_zscore:>+10.2f}")
    print(f"  Mean-Reversion Half-Life:           {receipt.mean_reversion_half_life:.1f} sessions")
    print(f"  Current Arbitrage Signal:           {receipt.current_signal}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print("=" * 80 + "\n")


def evt_report_command(args: argparse.Namespace) -> None:
    """Evaluate Extreme Value Theory (EVT) Peaks-Over-Threshold tail risk and GPD parameters."""
    from src.analytics.evt import evaluate_evt_tail_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    threshold_q = float(args.threshold_quantile) if getattr(args, "threshold_quantile", None) else 0.95

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col].dropna()

    receipt = evaluate_evt_tail_profile(
        ticker=ticker,
        prices=prices,
        threshold_quantile=threshold_q,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Extreme Value Theory (EVT) Peaks-Over-Threshold Tail Risk Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} sessions")
    print(f"  Threshold Quantile:           {receipt.threshold_quantile * 100:.1f}% percentile")
    print(f"  Loss Cutoff Threshold (u):    {receipt.threshold_u:.2f}% daily loss")
    print(f"  Tail Exceedances (N_u):       {receipt.exceedances_count} sessions")
    print("-" * 80)
    print("  Generalized Pareto Distribution (GPD) Parameters:")
    print(f"    Shape Parameter (xi / ξ):   {receipt.gpd_shape_xi:>+10.4f} ({receipt.tail_fatness_regime})")
    print(f"    Scale Parameter (beta / β): {receipt.gpd_scale_beta:>10.6f}")
    print("-" * 80)
    print("  Comparative Tail Risk Measures (Daily Loss %):")
    print(f"    {'Risk Model':<30} {'95% VaR':>12} {'99% VaR':>12} {'99% CVaR (ES)':>15}")
    print("    " + "-" * 71)
    print(f"    {'EVT Peaks-Over-Threshold (GPD)':<30} {receipt.var_95_pct:>11.2f}% {receipt.var_99_pct:>11.2f}% {receipt.cvar_99_pct:>14.2f}%")
    print(f"    {'Cornish-Fisher Expansion':<30} {'—':>12} {receipt.cornish_fisher_var_99_pct:>11.2f}% {'—':>15}")
    print(f"    {'Standard Gaussian':<30} {'—':>12} {receipt.gaussian_var_99_pct:>11.2f}% {'—':>15}")
    print("-" * 80)
    print(f"  Gaussian Tail Underestimation: {receipt.tail_risk_underestimation_pct:>+8.1f}% severe under-prediction")
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def entropy_report_command(args: argparse.Namespace) -> None:
    """Evaluate Market Information Entropy, Permutation Complexity, and Predictability Index."""
    from src.analytics.entropy import evaluate_market_entropy_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(args.window) if getattr(args, "window", None) else 60
    embedding_dim = int(args.embedding_dim) if getattr(args, "embedding_dim", None) else 3

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col].dropna()

    receipt = evaluate_market_entropy_profile(
        ticker=ticker,
        prices=prices,
        window=window,
        m=embedding_dim,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Market Information Entropy & Ordinal Complexity Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} sessions")
    print(f"  Analysis Window:              {receipt.window} sessions")
    print(f"  Embedding Dimension (m):      {receipt.embedding_dim}")
    print("-" * 80)
    print("  Information Entropy & Complexity Measures:")
    print(f"    Permutation Entropy (H_P):    {receipt.permutation_entropy:>10.4f} (0 = Deterministic, 1 = White Noise)")
    print(f"    Sample Entropy (SampEn):      {receipt.sample_entropy:>10.4f}")
    print(f"    Mean Trailing Entropy:        {receipt.mean_permutation_entropy:>10.4f}")
    print(f"    Market Predictability Index:  {receipt.predictability_index_pct:>9.2f}%")
    print("-" * 80)
    print(f"  Information Regime State:     {receipt.entropy_regime}")
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
