"""Asset pricing, factor attribution, and market microstructure CLI commands for NextOmni Stock."""

import argparse
import json

import src.data.db as db
from src.security.validators import validate_ticker


def optimal_execution_command(args: argparse.Namespace) -> None:
    """Evaluate Almgren & Chriss (2000) optimal execution trajectory and market impact."""
    from src.analytics.optimal_execution import evaluate_optimal_execution_plan

    ticker = validate_ticker(args.ticker)
    shares = float(args.shares)
    days = int(getattr(args, "days", 5))
    lam = float(getattr(args, "risk_aversion", 1e-6))

    receipt = evaluate_optimal_execution_plan(
        ticker=ticker,
        target_shares=shares,
        execution_days=days,
        risk_aversion_lambda=lam,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    action = "Liquidation (Sell)" if receipt.target_shares > 0 else "Acquisition (Buy)"
    print("\n" + "=" * 80)
    print("  NextOmni Stock: Almgren & Chriss (2000) Optimal Execution Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} ({action})")
    print(f"  Order Size:                   {abs(receipt.target_shares):,.0f} shares (Benchmark S_0: ${receipt.initial_price:.2f})")
    print(f"  Total Market Value:           ${receipt.total_market_value:,.2f}")
    print(f"  Execution Horizon:            {receipt.execution_days} sessions (Urgency Kappa: {receipt.urgency_parameter_kappa:.4f})")
    print(f"  Execution Half-Life:          {receipt.half_life_days:.2f} trading days")
    print(f"  Risk Aversion (Lambda):       {receipt.risk_aversion_lambda:.8f}")
    print("-" * 80)
    print("  Transaction Cost & Market Impact Metrics:")
    print(f"    Expected Total Shortfall:   ${receipt.expected_total_shortfall_dollars:>10.2f} ({receipt.expected_total_shortfall_bps:>6.2f} bps)")
    print(f"    Permanent Impact Cost:      ${receipt.expected_permanent_impact_dollars:>10.2f}")
    print(f"    Temporary Impact Cost:      ${receipt.expected_temporary_impact_dollars:>10.2f}")
    print(f"    Timing Risk (StdDev):       ${receipt.shortfall_std_dev_dollars:>10.2f}")
    print("-" * 80)
    print("  Discrete Execution Trajectory Schedule:")
    print(f"    {'Step':<6} {'Time(D)':<8} {'Start Shares':<14} {'Trade (n_j)':<14} {'Remaining':<14} {'Executed %':<10}")
    for step in receipt.trajectory_schedule:
        print(
            f"    {step['step']:<6} {step['time_day']:<8.1f} {step['inventory_start']:<14,.0f} "
            f"{step['trade_shares']:<14,.0f} {step['inventory_remaining']:<14,.0f} {step['percent_executed_pct']:<10.1f}%"
        )
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def fama_french_command(args: argparse.Namespace) -> None:
    """Evaluate Fama-French (1993) and Carhart (1997) multi-factor risk and alpha attribution."""
    from src.analytics.fama_french import evaluate_fama_french_profile

    ticker = validate_ticker(args.ticker)
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    lookback = int(getattr(args, "lookback", 60))

    df_obs = db.get_observations(ticker)
    if df_obs.empty or len(df_obs) < lookback + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date").reset_index(drop=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]

    receipt = evaluate_fama_french_profile(
        ticker=ticker,
        asset_prices=prices,
        benchmark_ticker=benchmark,
        lookback_window=lookback,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sig_label = "YES (p < 0.05)" if receipt.is_alpha_significant else "NO (p >= 0.05)"
    print("\n" + "=" * 80)
    print("  NextOmni Stock: Fama-French & Carhart (1997) Multi-Factor Attribution Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: SPY)")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Total History: {receipt.sample_sessions} sessions)")
    print(f"  Adjusted R-Squared:           {receipt.r_squared_adjusted * 100:.2f}% (R^2: {receipt.r_squared * 100:.2f}%)")
    print("-" * 80)
    print("  Alpha & Factor Loadings (White HC0 Robust Standard Errors):")
    print(f"    {'Factor':<22} {'Beta / Loading':<16} {'Std Error':<12} {'t-Stat':<12} {'p-Value':<10} {'Sig (5%)':<8}")
    for f in receipt.factor_loadings:
        sig_str = "YES" if f["is_significant_5pct"] else "no"
        print(
            f"    {f['factor_name']:<22} {f['beta']:>12.4f}    {f['std_error']:>10.4f}  "
            f"{f['t_stat']:>10.2f}  {f['p_value']:>8.4f}  {sig_str:>6}"
        )
    print("-" * 80)
    print("  Jensen's Alpha & Risk Decomposition (Annualized):")
    print(f"    Annualized Alpha:           {receipt.annualized_alpha_pct:>+8.2f}% ({receipt.alpha_daily_bps:>+6.1f} bps/day | t={receipt.alpha_t_stat:+.2f}, Sig: {sig_label})")
    print(f"    Total Return Volatility:    {receipt.total_annualized_vol_pct:>8.2f}% Ann")
    print(f"    Systematic Factor Vol:      {receipt.systematic_annualized_vol_pct:>8.2f}% Ann")
    print(f"    Idiosyncratic (Specific):   {receipt.idiosyncratic_annualized_vol_pct:>8.2f}% Ann ({receipt.idiosyncratic_variance_ratio_pct:.1f}% of Total Variance)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def black_litterman_command(args: argparse.Namespace) -> None:
    """Execute Black-Litterman (1992) Bayesian portfolio optimization & active view blending."""
    from src.analytics.black_litterman import evaluate_black_litterman_portfolio

    raw_tickers = [t.strip().upper() for t in args.universe.split(",") if t.strip()]
    universe = [validate_ticker(t) for t in raw_tickers]
    if len(universe) < 2:
        print("\nError: Universe must contain at least 2 distinct tickers.\n")
        return

    views_dict = {}
    if getattr(args, "views", None):
        raw_views = args.views.strip()
        if raw_views.startswith("{"):
            try:
                parsed = json.loads(raw_views)
                views_dict = {validate_ticker(k): float(v) for k, v in parsed.items()}
            except Exception as e:
                print(f"\nError: Invalid JSON views format: {e}\n")
                return
        else:
            for item in raw_views.split(","):
                if ":" in item:
                    k, v = item.split(":", 1)
                    views_dict[validate_ticker(k.strip())] = float(v.strip())

    tau = float(getattr(args, "tau", 0.05))
    delta = float(getattr(args, "risk_aversion", 2.5))
    lookback = int(getattr(args, "lookback", 120))
    denoise = not getattr(args, "no_denoise", False)

    try:
        receipt = evaluate_black_litterman_portfolio(
            universe=universe,
            views_dict=views_dict,
            tau=tau,
            risk_aversion_delta=delta,
            lookback_window=lookback,
            denoise_cov=denoise,
        )
    except Exception as ex:
        print(f"\nError: Black-Litterman optimization failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    denoise_status = "ACTIVE (RMT Marchenko-Pastur)" if receipt.is_rmt_denoised else "INACTIVE (Sample Cov)"
    print("\n" + "=" * 80)
    print("  NextOmni Stock: Black-Litterman (1992) Bayesian Portfolio Engine")
    print("=" * 80)
    print(f"  Asset Universe ({len(receipt.universe)}):        {', '.join(receipt.universe)}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Lookback: {receipt.lookback_window}d)")
    print(f"  Parameters:                   tau = {receipt.tau:.3f} | delta = {receipt.risk_aversion_delta:.2f} | Views = {receipt.views_count}")
    print(f"  Covariance Denoising:         {denoise_status}")
    print("-" * 80)
    print("  Bayesian Return & Constrained Allocation Decomposition:")
    print(f"    {'Ticker':<10} {'Market Wgt':<12} {'Prior Ret (Pi)':<16} {'Posterior Ret (μ)':<18} {'BL Optimal Wgt':<16} {'Shift (Δw)':<10}")
    for alloc in receipt.allocations:
        shift_sign = "+" if alloc["weight_shift"] >= 0 else ""
        print(
            f"    {alloc['ticker']:<10} {alloc['market_weight'] * 100:>10.2f}%  "
            f"{alloc['prior_return_ann_pct']:>14.2f}%  "
            f"{alloc['posterior_return_ann_pct']:>16.2f}%  "
            f"{alloc['optimal_weight'] * 100:>14.2f}%  "
            f"{shift_sign}{alloc['weight_shift'] * 100:>8.2f}%"
        )
    print("-" * 80)
    print("  Portfolio Risk & Return Aggregate Performance:")
    print(f"    Expected Annual Return:     {receipt.expected_portfolio_return_ann_pct:>+8.2f}% Ann (Market Prior: {receipt.prior_market_return_ann_pct:>+8.2f}%)")
    print(f"    Portfolio Annualized Vol:   {receipt.expected_portfolio_vol_ann_pct:>8.2f}% Ann")
    print(f"    Portfolio Sharpe Ratio:     {receipt.sharpe_ratio:>+8.2f} (Rf = 4.0%)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def idiosyncratic_vol_command(args: argparse.Namespace) -> None:
    """Evaluate Ang, Hodrick, Xing & Zhang (2006, 2009) Idiosyncratic Volatility & Higher Moments."""
    from src.analytics.idiosyncratic_volatility import evaluate_idiosyncratic_volatility_profile

    ticker = validate_ticker(args.ticker)
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    lookback = int(getattr(args, "lookback", 60))

    df_obs = db.get_observations(ticker)
    if df_obs.empty or len(df_obs) < lookback + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date").reset_index(drop=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]

    try:
        receipt = evaluate_idiosyncratic_volatility_profile(
            ticker=ticker,
            asset_prices=prices,
            benchmark_ticker=benchmark,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Idiosyncratic volatility evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Ang et al. (2006) Idiosyncratic Volatility & Higher Moments Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Total Aligned: {receipt.sample_sessions} sessions)")
    print(f"  Annualized Alpha:             {receipt.annualized_alpha_pct:>+8.2f}% Ann")
    print(f"  Total Return Volatility:      {receipt.total_annualized_vol_pct:>8.2f}% Ann")
    print(f"  R-Squared (Carhart 4-Factor): {receipt.r_squared * 100:>8.2f}%")
    print("-" * 80)
    print("  Idiosyncratic Dispersion & Downside Asymmetry:")
    print(f"    Idiosyncratic Vol (IVOL):   {receipt.idiosyncratic_vol_ann_pct:>8.2f}% Ann ({receipt.idiosyncratic_variance_ratio_pct:.1f}% of Total Variance)")
    print(f"    Downside IVOL (IVOL^-):     {receipt.downside_idiosyncratic_vol_ann_pct:>8.2f}% Ann (Downside Ratio: {receipt.downside_ivol_ratio:.2f})")
    print(f"    Idiosyncratic Skewness:     {receipt.idiosyncratic_skewness:>+8.2f} (Boyer et al. 2010 Lottery Bias)")
    print(f"    Idiosyncratic Kurtosis:     {receipt.idiosyncratic_kurtosis:>8.2f} (Fat-Tail Excess)")
    print(f"    Idiosyncratic Info Ratio:   {receipt.idiosyncratic_information_ratio:>+8.2f} (Alpha / IVOL)")
    print("-" * 80)
    print("  Ang et al. (2006) Cross-Sectional Pricing Anomaly Assessment:")
    print(f"    Anomaly Risk Regime:        {receipt.ivol_anomaly_regime}")
    print(f"    Expected Return Haircut:    -{receipt.ivol_expected_return_haircut_pct:.2f}% / year (Cross-sectional penalty)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def liquidity_beta_command(args: argparse.Namespace) -> None:
    """Evaluate Pástor & Stambaugh (2003) Systematic Liquidity Risk Factor & Liquidity Beta."""
    from src.analytics.pastor_stambaugh import evaluate_pastor_stambaugh_profile

    ticker = validate_ticker(args.ticker)
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    lookback = int(getattr(args, "lookback", 60))

    df_obs = db.get_observations(ticker)
    if df_obs.empty or len(df_obs) < lookback + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date").reset_index(drop=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]
    volumes = df_obs["volume"]

    try:
        receipt = evaluate_pastor_stambaugh_profile(
            ticker=ticker,
            asset_prices=prices,
            asset_volumes=volumes,
            benchmark_ticker=benchmark,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Pástor-Stambaugh liquidity evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sig_str = "YES (p < 0.05)" if receipt.is_liquidity_beta_significant else "NO (p >= 0.05)"
    print("\n" + "=" * 80)
    print("  NextOmni Stock: Pástor & Stambaugh (2003) Systematic Liquidity Risk Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Total Aligned: {receipt.sample_sessions} sessions)")
    print(f"  Annualized Alpha:             {receipt.annualized_alpha_pct:>+8.2f}% Ann")
    print(f"  Market Beta (β_M):            {receipt.market_beta:>8.2f}")
    print(f"  Model R-Squared:              {receipt.r_squared * 100:>8.2f}%")
    print("-" * 80)
    print("  Systematic Liquidity Sensitivity & Risk Premium:")
    print(f"    Liquidity Beta (β_L):       {receipt.liquidity_beta:>+8.3f} (t={receipt.liquidity_beta_t_stat:>+6.2f}, Sig: {sig_str})")
    print(f"    Order Flow Gamma (γ):       {receipt.average_price_impact_gamma:>+8.4f} (Price Impact Reversal)")
    print(f"    Liquidity Risk Regime:      {receipt.liquidity_risk_regime}")
    print(f"    Expected Liquidity Premium: {receipt.expected_liquidity_premium_pct:>+8.2f}% / year (Cross-sectional premium)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def fama_macbeth_command(args: argparse.Namespace) -> None:
    """Execute Fama & MacBeth (1973) Two-Pass Cross-Sectional Asset Pricing & Factor Premia estimation."""
    from src.analytics.fama_macbeth import evaluate_fama_macbeth_profile

    raw_tickers = [t.strip().upper() for t in args.universe.split(",") if t.strip()]
    universe = [validate_ticker(t) for t in raw_tickers]
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    lookback = int(getattr(args, "lookback", 120))

    if len(universe) < 4:
        print("\nError: Universe must contain at least 4 distinct tickers for cross-sectional regression.\n")
        return

    try:
        receipt = evaluate_fama_macbeth_profile(
            universe=universe,
            benchmark_ticker=benchmark,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Fama-MacBeth evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    status_str = "REJECTED (p < 0.05)" if receipt.is_model_rejected_5pct else "SUPPORTED (p >= 0.05)"
    print("\n" + "=" * 80)
    print("  NextOmni Stock: Fama & MacBeth (1973) Two-Pass Asset Pricing Engine")
    print("=" * 80)
    print(f"  Asset Universe ({len(receipt.universe)}):        {', '.join(receipt.universe)}")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Total Aligned: {receipt.sample_sessions} sessions)")
    print(f"  Cross-Sectional R-Squared:    {receipt.cross_sectional_r_squared * 100:>8.2f}%")
    print(f"  Pricing Error RMSE:           {receipt.pricing_error_rmse_ann_pct:>8.2f}% Ann (Unexplained Alpha)")
    print(f"  Pricing Model Test:           {status_str}")
    print("-" * 80)
    print("  Cross-Sectional Factor Risk Premia (with Shanken 1992 Errors-in-Variables):")
    print(f"    {'Factor':<12} {'Premium (Ann)':<16} {'t-Stat (FM)':<14} {'t-Stat (Shanken)':<18} {'p-Val':<10} {'Sig (5%)':<8}")
    for p in receipt.factor_premia:
        sig_str = "YES" if p["is_significant_5pct"] else "no"
        print(
            f"    {p['factor_name']:<12} {p['risk_premium_ann_pct']:>12.2f}%  "
            f"{p['t_stat_fm']:>12.2f}  "
            f"{p['t_stat_shanken']:>16.2f}  "
            f"{p['p_value_shanken']:>8.4f}  {sig_str:>6}"
        )
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def higher_moments_command(args: argparse.Namespace) -> None:
    """Evaluate Harvey-Siddique (2000) Co-Skewness & Dittmar (2002) Co-Kurtosis Higher-Moment Asset Pricing."""
    from src.analytics.higher_moments import evaluate_higher_moments_profile

    ticker = validate_ticker(args.ticker)
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    lookback = int(getattr(args, "lookback", 60))

    df_obs = db.get_observations(ticker)
    if df_obs.empty or len(df_obs) < lookback + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date").reset_index(drop=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]

    try:
        receipt = evaluate_higher_moments_profile(
            ticker=ticker,
            asset_prices=prices,
            benchmark_ticker=benchmark,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Higher-moments asset pricing evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sig_sks = "YES (p < 0.05)" if receipt.is_coskewness_significant else "no (p >= 0.05)"
    sig_ckt = "YES (p < 0.05)" if receipt.is_cokurtosis_significant else "no (p >= 0.05)"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Harvey-Siddique & Dittmar Higher-Moment Asset Pricing Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Total Aligned: {receipt.sample_sessions} sessions)")
    print(f"  Market Beta (β_M):            {receipt.market_beta:>8.2f}")
    print(f"  Four-Moment Alpha:            {receipt.annualized_alpha_pct:>+8.2f}% Ann (R²: {receipt.four_moment_r_squared * 100:.1f}%)")
    print("-" * 80)
    print("  Higher-Order Systematic Co-Moments:")
    print(f"    Co-Skewness (β_SKS):        {receipt.coskewness_beta:>+8.3f} (t={receipt.coskewness_t_stat:>+6.2f}, Sig: {sig_sks})")
    print(f"    Co-Kurtosis (β_CKT):        {receipt.cokurtosis_beta:>8.3f} (t={receipt.cokurtosis_t_stat:>+6.2f}, Sig: {sig_ckt})")
    print("-" * 80)
    print("  Higher-Moment Risk Assessment & Expected Return Premia:")
    print(f"    Risk Regime:                {receipt.higher_moment_risk_regime}")
    print(f"    Co-Skewness Premium:        {receipt.expected_coskewness_premium_pct:>+8.2f}% / year (-3.6% * β_SKS)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def merton_credit_command(args: argparse.Namespace) -> None:
    """Evaluate Robert C. Merton (1974) Structural Credit Risk & Distance-to-Default (DD)."""
    from src.analytics.merton_credit import evaluate_merton_credit_profile

    ticker = validate_ticker(args.ticker)
    debt = float(getattr(args, "debt", 0.0))
    shares = getattr(args, "shares", None)
    if shares is not None:
        shares = float(shares)
    equity_val = getattr(args, "market_cap", None)
    if equity_val is not None:
        equity_val = float(equity_val)
    vol = getattr(args, "volatility", None)
    if vol is not None:
        vol = float(vol)
    rf = float(getattr(args, "risk_free", 0.045))
    horizon = float(getattr(args, "horizon", 1.0))
    lookback = int(getattr(args, "lookback", 60))

    try:
        receipt = evaluate_merton_credit_profile(
            ticker=ticker,
            debt_value=debt,
            shares_outstanding=shares,
            equity_value=equity_val,
            equity_volatility=vol,
            risk_free_rate_ann=rf,
            horizon_years=horizon,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Merton structural credit evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Merton (1974) Structural Credit Risk & Distance-to-Default Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Equity Market Value (E):      ${receipt.equity_value:,.0f} (Vol: {receipt.annualized_equity_volatility * 100:.2f}%)")
    print(f"  Debt Liabilities (D):         ${receipt.debt_value:,.0f} (Horizon T: {receipt.horizon_years:.1f} yr, Rf: {receipt.risk_free_rate_ann * 100:.2f}%)")
    print("-" * 80)
    print("  Structural Implied Asset State (Option Inversion):")
    print(f"    Implied Firm Assets (V_A):  ${receipt.implied_asset_value:,.0f}")
    print(f"    Implied Asset Vol (σ_A):    {receipt.implied_asset_volatility * 100:>8.2f}%")
    print(f"    Leverage Ratio (D / V_A):   {receipt.leverage_ratio_pct:>8.2f}%")
    print("-" * 80)
    print("  Default Probability & Structural Credit Spread:")
    print(f"    Distance-to-Default (DD):   {receipt.distance_to_default:>+8.2f} std devs (Risk-Neutral d2: {receipt.risk_neutral_dd:>+8.2f})")
    print(f"    Default Probability (π):    {receipt.default_probability_pct:>8.4f}%")
    print(f"    Implied Credit Spread:      {receipt.implied_credit_spread_bps:>8.1f} bps")
    print(f"    Credit Distress Regime:     {receipt.distress_regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def hasbrouck_var_command(args: argparse.Namespace) -> None:
    """Evaluate Joel Hasbrouck (1991) Vector Autoregression (VAR) Price Discovery & Information Share."""
    from src.analytics.hasbrouck_var import evaluate_hasbrouck_var_profile

    ticker = validate_ticker(args.ticker)
    lags = int(getattr(args, "lags", 5))
    horizon = int(getattr(args, "horizon", 20))
    lookback = int(getattr(args, "lookback", 120))

    try:
        receipt = evaluate_hasbrouck_var_profile(
            ticker=ticker,
            var_lags=lags,
            irf_horizon=horizon,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Hasbrouck VAR evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hasbrouck (1991) VAR Price Discovery & Information Share")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Lags p={receipt.var_lags}, IRF H={receipt.irf_horizon})")
    print("-" * 80)
    print("  Price Impact Decomposition (Unexpected 1-σ Trade Shock):")
    print(f"    Contemporaneous Impact:     {receipt.contemporaneous_impact_bps:>+8.2f} bps (b0 initial trade response)")
    print(f"    Permanent Impact I(∞):      {receipt.permanent_impact_bps:>+8.2f} bps (Private Information Content)")
    print(f"    Transient Friction S0:      {receipt.transient_impact_bps:>+8.2f} bps (Bid-Ask Bounce / Inventory Decay)")
    print(f"    Permanent Ratio:            {receipt.permanent_to_total_ratio_pct:>8.1f}%")
    print("-" * 80)
    print("  Hasbrouck Random-Walk Variance Decomposition:")
    print(f"    Trade Info Share (R_w²):    {receipt.information_share_rw2_pct:>8.2f}% of random walk volatility")
    print(f"    Public News Volatility:     {receipt.public_innovation_bps:>8.2f} bps (Non-trade macro innovations)")
    print(f"    Market Quality Regime:      {receipt.market_quality_regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def vrp_command(args: argparse.Namespace) -> None:
    """Evaluate Bollerslev, Tauchen & Zhou (2009) Variance Risk Premium (VRP) & Volatility-of-Volatility."""
    from src.analytics.variance_risk_premium import evaluate_variance_risk_premium_profile

    ticker = validate_ticker(args.ticker)
    iv = getattr(args, "iv", None)
    if iv is not None:
        iv = float(iv)
    horizon = int(getattr(args, "horizon", 21))
    lookback = int(getattr(args, "lookback", 120))

    try:
        receipt = evaluate_variance_risk_premium_profile(
            ticker=ticker,
            implied_volatility=iv,
            horizon_sessions=horizon,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: Variance Risk Premium evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sig_str = "YES (p < 0.05)" if receipt.predictive_p_value < 0.05 else f"no (p = {receipt.predictive_p_value:.3f})"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Bollerslev et al. (2009) Variance Risk Premium Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Forecast Horizon:             {receipt.horizon_sessions} sessions (~1 trading month)")
    print(f"  Implied Volatility (IV):      {receipt.implied_volatility_pct:>8.2f}% (Variance: {receipt.implied_variance:.4f})")
    print(f"  Realized Volatility (RV):     {receipt.realized_volatility_pct:>8.2f}% (Variance: {receipt.realized_variance:.4f})")
    print("-" * 80)
    print("  Variance Risk Premium Spread & Volatility of Volatility:")
    print(f"    Variance Risk Premium (VRP):{receipt.variance_risk_premium:>+8.2f} pts ((IV² - RV²) * 100)")
    print(f"    Volatility Spread:          {receipt.volatility_spread_pct_points:>+8.2f} percentage points (IV - RV)")
    print(f"    Volatility-of-Vol (VoV):    {receipt.volatility_of_volatility_pct:>8.2f}% (Annualized VVIX proxy)")
    print(f"    VRP Regime:                 {receipt.vrp_regime}")
    print("-" * 80)
    print(f"  Bollerslev Forward Return Prediction ({receipt.horizon_sessions}-Session Forward Return):")
    print(f"    Predicted Forward Return:   {receipt.predicted_forward_return_pct:>+8.2f}% (R² = {receipt.r_squared_pct:.1f}%)")
    print(f"    Predictive Beta (β_VRP):    {receipt.predictive_beta_vrp:>+8.4f} (t={receipt.predictive_t_stat:>+6.2f}, Sig: {sig_str})")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
