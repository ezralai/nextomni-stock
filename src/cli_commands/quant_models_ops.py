"""Quantitative volatility, tail-risk, regime, and liquidity CLI commands for NextOmni Stock.

Extracted from src/cli.py to keep quantitative model CLI orchestration modular while
maintaining 100% backward compatibility via re-exports in src/cli.py.
"""

import argparse
import json

from src.security.validators import validate_ticker


def garch_volatility_command(args: argparse.Namespace) -> None:
    """Evaluate Asymmetric GJR-GARCH(1, 1) volatility forecasting and forward term structure."""
    from src.analytics.garch import evaluate_garch_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    model_choice = str(getattr(args, "model", "gjr")).lower().strip()
    asymmetric = model_choice != "standard"

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col].dropna()

    receipt = evaluate_garch_profile(
        ticker=ticker,
        prices=prices,
        asymmetric=asymmetric,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Asymmetric GJR-GARCH(1, 1) Volatility Forecasting Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} sessions")
    print(f"  Specification Model:          {receipt.model_type}")
    print("-" * 80)
    print("  QMLE Conditional Variance Parameters:")
    print(f"    Baseline Intercept (omega / ω):       {receipt.omega:.8e}")
    print(f"    Symmetric Shock (alpha / α):          {receipt.alpha:>10.4f}")
    print(f"    Asymmetric Leverage (gamma / γ):      {receipt.gamma_asymmetry:>10.4f}")
    print(f"    Persistence GARCH (beta / β):         {receipt.beta:>10.4f}")
    print(f"    Variance Persistence (phi / φ):       {receipt.persistence_phi:>10.4f}")
    print(f"    Leverage Asymmetry Ratio (α+γ)/α:     {receipt.leverage_asymmetry_ratio:>9.2f}x bad news volatility amplification")
    print("-" * 80)
    print("  Annualized Volatility Levels & Forward Term Structure:")
    print(f"    Current Conditional Volatility:       {receipt.current_conditional_volatility_ann_pct:>9.2f}% annualized")
    print(f"    Unconditional Long-Term Volatility:   {receipt.unconditional_volatility_ann_pct:>9.2f}% annualized")
    print("    Forward Term Structure Projections:")
    for h_label, h_val in receipt.term_structure_forecast_ann_pct.items():
        print(f"      {h_label:<20} {h_val:>10.2f}% annualized")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def resampled_frontier_command(args: argparse.Namespace) -> None:
    """Evaluate Michaud (1998) Resampled Efficient Frontier and compare with Classical Markowitz."""
    from src.analytics.resampled_portfolio import evaluate_resampled_frontier_profile

    raw_tickers = args.tickers
    if isinstance(raw_tickers, str):
        ticker_list = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
    else:
        ticker_list = [str(t).strip().upper() for t in raw_tickers if str(t).strip()]

    simulations = int(getattr(args, "simulations", 100))
    points = int(getattr(args, "points", 15))
    rf = float(getattr(args, "risk_free_rate", 0.04))

    receipt = evaluate_resampled_frontier_profile(
        tickers=ticker_list,
        num_simulations=simulations,
        num_frontier_points=points,
        risk_free_rate=rf,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Michaud (1998) Resampled Efficiency & Robust Frontier")
    print("=" * 80)
    print(f"  Asset Universe:               {', '.join(receipt.tickers)}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions")
    print(f"  Monte Carlo Simulations:      {receipt.num_simulations} paths")
    print(f"  Frontier Discrete Points:     {receipt.num_frontier_points}")
    print(f"  Shrinkage Intensity:          {receipt.shrinkage_intensity:.4f}")
    print(f"  Risk-Free Rate:               {receipt.risk_free_rate_pct:.2f}%")
    print("-" * 80)
    print("  Maximum Sharpe Ratio Allocations Comparison:")
    print("    Metric                       Classical Markowitz         Michaud Resampled")
    print(f"    Expected Annual Return:      {receipt.classical_max_sharpe.expected_return_ann_pct:>18.2f}%      {receipt.resampled_max_sharpe.expected_return_ann_pct:>18.2f}%")
    print(f"    Annualized Volatility:       {receipt.classical_max_sharpe.volatility_ann_pct:>18.2f}%      {receipt.resampled_max_sharpe.volatility_ann_pct:>18.2f}%")
    print(f"    Sharpe Ratio:                {receipt.classical_max_sharpe.sharpe_ratio:>19.3f}       {receipt.resampled_max_sharpe.sharpe_ratio:>19.3f}")
    print(f"    Effective Assets (N_eff):    {receipt.classical_max_sharpe.effective_assets:>19.2f}       {receipt.resampled_max_sharpe.effective_assets:>19.2f}")
    print(f"    Michaud Diversification Gain: {receipt.michaud_diversification_gain_pct:>+18.1f}%")
    print("-" * 80)
    print("  Asset Weights Comparison at Maximum Sharpe:")
    print("    Ticker            Classical Markowitz         Michaud Resampled         Dispersion (Std)")
    for t in receipt.tickers:
        cw = receipt.classical_max_sharpe.weights.get(t, 0.0) * 100.0
        rw = receipt.resampled_max_sharpe.weights.get(t, 0.0) * 100.0
        sd = receipt.weight_stability_dispersion.get(t, 0.0) * 100.0
        print(f"    {t:<14}    {cw:>16.1f}%         {rw:>16.1f}%         {sd:>15.1f}%")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def price_impact_command(args: argparse.Namespace) -> None:
    """Evaluate Kyle's (1985) Informed Trading Lambda and market price impact."""
    from src.analytics.price_impact import evaluate_price_impact_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(getattr(args, "window", 60))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 20:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    receipt = evaluate_price_impact_profile(
        ticker=ticker,
        prices=df_obs[price_col],
        volumes=df_obs["volume"],
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Kyle's (1985) Informed Trading Lambda & Price Impact Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} sessions (Window: {receipt.rolling_window}D)")
    print(f"  Adverse Selection Regime:     {receipt.adverse_selection_regime}")
    print("-" * 80)
    print("  Kyle's Lambda & Market Depth:")
    print(f"    Kyle's Lambda (Percent):      {receipt.kyle_lambda_pct_per_million:.6f}% per $1,000,000 net order flow")
    print(f"    Kyle's Lambda (Dollar/Shares): ${receipt.kyle_lambda_abs_per_k_shares:.6f} per 1,000 shares")
    print(f"    Market Depth (1% Price Move): ${receipt.market_depth_millions:.2f} Million order flow required")
    print(f"    Huber Regression R-Squared:   {receipt.r_squared:.4f}")
    print("-" * 80)
    print("  Trading Volume & Liquidity Baseline:")
    print(f"    21-Day Average Daily Volume:  {receipt.average_daily_volume_shares:,.0f} shares")
    print(f"    Average Daily Dollar Volume:  ${receipt.average_daily_dollar_volume:,.2f}")
    print("-" * 80)
    print("  Square-Root Law Projected Execution Price Impact:")
    print(f"    1% ADV Order Size:            {receipt.sqrt_impact_1pct_adv_bps:>8.2f} basis points (bps)")
    print(f"    5% ADV Order Size:            {receipt.sqrt_impact_5pct_adv_bps:>8.2f} basis points (bps)")
    print(f"    10% ADV Order Size:           {receipt.sqrt_impact_10pct_adv_bps:>8.2f} basis points (bps)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def tail_shape_command(args: argparse.Namespace) -> None:
    """Evaluate robust quantile tail shape, Moors kurtosis, and crash asymmetry."""
    from src.analytics.tail_shape import evaluate_tail_shape_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(getattr(args, "window", 120))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 30:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    receipt = evaluate_tail_shape_profile(
        ticker=ticker,
        prices=df_obs[price_col],
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Robust Quantile Tail Shape & Moors Kurtosis Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Window: {receipt.rolling_window}D)")
    print(f"  Tail Shape Regime:            {receipt.tail_shape_regime}")
    print("-" * 80)
    print("  Quantile Fat-Tailedness & Kurtosis:")
    print(f"    Moors Quantile Kurtosis:      {receipt.moors_quantile_kurtosis:.4f} (Normal Benchmark: 1.2330)")
    print(f"    Moors Excess Kurtosis:        {receipt.moors_excess_kurtosis:+.4f}")
    print(f"    Hogg Tail Weight Indicator:   {receipt.hogg_tail_weight:.4f} (Normal Benchmark: 2.5800)")
    print("-" * 80)
    print("  Quantile Asymmetry & Crash Susceptibility:")
    print(f"    Bowley Quantile Skewness:     {receipt.bowley_quantile_skewness:+.4f} ([-1.0, +1.0])")
    print(f"    Tail Asymmetry Ratio (L/R):   {receipt.tail_asymmetry_ratio:.3f}x downside vs upside tail depth")
    print(f"    Left 1% Tail Depth (Loss):    {receipt.left_tail_depth_1pct:.2f}%")
    print(f"    Right 1% Tail Depth (Gain):   {receipt.right_tail_depth_1pct:.2f}%")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def pain_index_command(args: argparse.Namespace) -> None:
    """Evaluate Burke Ratio, Becker Pain Index, and Ulcer Performance Index."""
    from src.analytics.drawdown_analytics import evaluate_drawdown_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    rf = float(getattr(args, "risk_free_rate", 0.04))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 15:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    receipt = evaluate_drawdown_profile(
        ticker=ticker,
        prices=df_obs[price_col],
        risk_free_rate=rf,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Burke Ratio, Becker Pain Index & Drawdown Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions")
    print(f"  Annualized Return:            {receipt.annualized_return_pct:+.2f}% (Risk-Free: {receipt.risk_free_rate_pct:.2f}%)")
    print(f"  Maximum Drawdown:             {receipt.max_drawdown_pct:.2f}% (Current: {receipt.current_drawdown_pct:.2f}%)")
    print(f"  Under-Water State:            {'ACTIVE DRAWDOWN' if receipt.is_in_drawdown else 'AT HIGH-WATER MARK'}")
    print(f"  Longest Drawdown Duration:    {receipt.max_drawdown_duration_sessions} trading sessions")
    print(f"  Discrete Drawdown Episodes:   {receipt.num_discrete_drawdowns} valleys")
    print("-" * 80)
    print("  Path-Dependent Pain & Drawdown Metrics:")
    print(f"    Becker (2001) Pain Index:     {receipt.pain_index_pct:>8.2f}% average time under water")
    print(f"    Becker Pain Ratio:            {receipt.pain_ratio:>8.3f} excess return per unit average drawdown")
    print(f"    Burke (1994) Ratio:           {receipt.burke_ratio:>8.3f} quadratic penalty on drawdown valleys")
    print(f"    Martin (1989) Ulcer Index:    {receipt.ulcer_index_pct:>8.2f}% RMS drawdown")
    print(f"    Ulcer Performance Index (UPI):{receipt.ulcer_performance_index:>8.3f} Martin ratio")
    print(f"    Calmar Ratio (Ann/MaxDD):     {receipt.calmar_ratio:>8.3f}")
    print(f"    Sterling Ratio (Ann/Top5 DD): {receipt.sterling_ratio:>8.3f}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def markov_regime_command(args: argparse.Namespace) -> None:
    """Evaluate Hamilton (1989) two-state Markov-switching dynamic regime model."""
    from src.analytics.markov_regime import evaluate_markov_regime_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(getattr(args, "window", 120))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 40:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    receipt = evaluate_markov_regime_profile(
        ticker=ticker,
        prices=df_obs[price_col],
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hamilton (1989) Two-State Markov-Switching Regime Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Window: {receipt.rolling_window}D)")
    print(f"  Current Inferred Regime:      {receipt.current_regime}")
    print(f"  Crisis State Probability:     {receipt.current_crisis_probability * 100:>6.2f}% (P(S_T = 1))")
    print(f"  Model Log-Likelihood:         {receipt.log_likelihood:>8.2f}")
    print("-" * 80)
    print("  State Characteristics (Annualized Moments):")
    print(f"    State 0 (Low Vol Expansion):  {receipt.state_0_volatility_ann_pct:>6.2f}% Ann Vol, {receipt.state_0_mean_ann_pct:>+6.2f}% Ann Mean")
    print(f"    State 1 (High Vol Crisis):    {receipt.state_1_volatility_ann_pct:>6.2f}% Ann Vol, {receipt.state_1_mean_ann_pct:>+6.2f}% Ann Mean ({receipt.volatility_ratio_state1_to_state0:.1f}x Vol Amplification)")
    print("-" * 80)
    print("  Regime Transition Probabilities & Expected Persistence:")
    print(f"    P(Stay in State 0 | S0):      {receipt.p00_persistence:>6.4f} (Expected Duration: {receipt.expected_low_vol_duration_sessions:.1f} sessions)")
    print(f"    P(Stay in State 1 | S1):      {receipt.p11_persistence:>6.4f} (Expected Duration: {receipt.expected_high_vol_duration_sessions:.1f} sessions)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def rmt_denoise_command(args: argparse.Namespace) -> None:
    """Evaluate Marchenko-Pastur (1967) RMT covariance matrix denoising and detrending."""
    from src.analytics.rmt_denoiser import evaluate_rmt_denoising_profile

    raw_tickers = getattr(args, "tickers", None)
    ticker_list = None
    if raw_tickers:
        if isinstance(raw_tickers, str):
            ticker_list = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
        else:
            ticker_list = [str(t).strip().upper() for t in raw_tickers if str(t).strip()]

    exchange = getattr(args, "exchange", None)
    lookback = int(getattr(args, "lookback", 252))
    method = getattr(args, "method", "constant_residual")
    detrend = bool(getattr(args, "detrend", False))

    receipt, raw_cov, denoised_cov = evaluate_rmt_denoising_profile(
        tickers=ticker_list,
        exchange=exchange,
        lookback_sessions=lookback,
        method=method,
        detrend=detrend,
    )

    if getattr(args, "json", False):
        out = {
            "receipt": receipt.to_dict(),
            "raw_covariance": raw_cov.to_dict(),
            "denoised_covariance": denoised_cov.to_dict(),
        }
        print(json.dumps(out, indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Marchenko-Pastur (1967) RMT Covariance Denoising Engine")
    print("=" * 80)
    print(f"  Asset Universe:               {', '.join(receipt.tickers)}")
    print(f"  Sample Dimensions:            {receipt.num_assets} assets x {receipt.sample_sessions} sessions (q = {receipt.q_ratio:.2f})")
    print(f"  Denoising Method:             {receipt.method} (Detrend Market Mode: {receipt.is_detrended})")
    print(f"  Fitted Noise Variance:        {receipt.fitted_noise_variance:.4f}")
    print(f"  Marchenko-Pastur Null Band:   [{receipt.noise_floor_lambda_minus:.4f}, {receipt.noise_cutoff_lambda_plus:.4f}] (Lambda+ Cutoff)")
    print("-" * 80)
    print(f"  Signal Eigenvalues (> L+):    {receipt.num_signal_eigenvalues} modes ({receipt.signal_variance_ratio_pct:.1f}% Total Variance)")
    print(f"  Noise Eigenvalues (<= L+):    {receipt.num_noise_eigenvalues} modes (Shrunk / Constant Residual)")
    print("-" * 80)
    print("  Condition Number (Matrix Stability):")
    print(f"    Raw Empirical Matrix:       {receipt.condition_number_raw:>10.2f}")
    print(f"    RMT Denoised Matrix:        {receipt.condition_number_denoised:>10.2f}")
    print(f"    Stability Improvement:      {receipt.condition_number_improvement_ratio:>10.1f}x reduction")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def jump_test_command(args: argparse.Namespace) -> None:
    """Evaluate Barndorff-Nielsen & Shephard (2004, 2006) Bipower Variation and Jump Decomposition."""
    from src.analytics.jump_diffusion import evaluate_jump_diffusion_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(getattr(args, "window", 21))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < window + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    receipt = evaluate_jump_diffusion_profile(
        ticker=ticker,
        prices=df_obs[price_col],
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Barndorff-Nielsen & Shephard (2004, 2006) Jump Detection Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Lookback Window: {receipt.window}D)")
    print(f"  Jump Regime:                  {receipt.jump_regime}")
    print(f"  Statistically Significant:    {'YES (p < 0.05)' if receipt.has_significant_jump else 'NO (Continuous Brownian Path)'}")
    print("-" * 80)
    print("  Quadratic Variation Volatility Decomposition (Annualized):")
    print(f"    Total Realized Volatility:  {receipt.annualized_total_vol_pct:>6.2f}% Ann (RV = {receipt.realized_variance:.6f})")
    print(f"    Continuous Path Volatility: {receipt.annualized_continuous_vol_pct:>6.2f}% Ann (BV = {receipt.bipower_variation:.6f})")
    print(f"    Jump Component Volatility:  {receipt.annualized_jump_vol_pct:>6.2f}% Ann (JV = {receipt.jump_variation:.6f})")
    print(f"    Jump Variance Proportion:   {receipt.jump_contribution_ratio * 100:>6.2f}% of Total Quadratic Variation")
    print("-" * 80)
    print("  BNS Asymptotic Hypothesis Test Statistics:")
    print(f"    BNS Z-Score:                {receipt.bns_z_statistic:>8.4f} (Standard Normal N(0, 1))")
    print(f"    One-Sided p-value:          {receipt.p_value:>8.4f}")
    print(f"    Tri-power Quarticity (TQ):  {receipt.tripower_quarticity:>12.8f}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def effective_spread_command(args: argparse.Namespace) -> None:
    """Evaluate Richard Roll (1984) Effective Bid-Ask Spread and Composite Execution Friction."""
    from src.analytics.effective_spread import evaluate_effective_spread_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    window = int(getattr(args, "window", 21))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < window + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]
    high = df_obs["high"] if "high" in df_obs.columns else None
    low = df_obs["low"] if "low" in df_obs.columns else None
    volumes = df_obs["volume"] if "volume" in df_obs.columns else None

    receipt = evaluate_effective_spread_profile(
        ticker=ticker,
        prices=prices,
        high=high,
        low=low,
        volumes=volumes,
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Richard Roll (1984) Effective Bid-Ask Spread Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Lookback Window: {receipt.window}D)")
    print(f"  Mean Price Level:             ${receipt.mean_price:.2f}")
    print(f"  Liquidity Friction Tier:      {receipt.liquidity_tier}")
    print(f"  Autocovariance Regime:        {'Positive (Trending / Momentum)' if receipt.has_positive_autocovariance else 'Negative (Dealer Order Bounce)'}")
    print("-" * 80)
    print("  Implicit Bid-Ask Spread Metrics:")
    print(f"    Roll Dollar Spread:         ${receipt.roll_spread_dollars:.4f}")
    print(f"    Roll Percentage Spread:      {receipt.roll_spread_pct:>6.2f}%")
    print(f"    Signed Continuous Spread:    {receipt.signed_roll_spread_pct:>6.2f}% (Chu, Stivers & Truong)")
    print(f"    Corwin-Schultz Spread:       {receipt.corwin_schultz_spread_pct:>6.2f}% (High-Low 2-Day Range)")
    print(f"    Serial Autocovariance:       {receipt.serial_autocovariance:>10.6f} (gamma_1)")
    print("-" * 80)
    print("  Composite Trading Execution Friction:")
    print(f"    Inferred Round-Trip Cost:    {receipt.composite_round_trip_bps:>6.1f} bps ({receipt.composite_round_trip_bps / 100.0:.2f}%)")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def downside_beta_command(args: argparse.Namespace) -> None:
    """Evaluate Ang, Chen & Xing (2006) Downside Beta and Realized Semivariance."""
    from src.analytics.downside_risk import evaluate_downside_risk_profile
    from src.data.db import get_observations

    ticker = validate_ticker(args.ticker)
    benchmark = validate_ticker(getattr(args, "benchmark", "SPY"))
    window = int(getattr(args, "window", 60))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < window + 1:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col]

    receipt = evaluate_downside_risk_profile(
        ticker=ticker,
        asset_prices=prices,
        benchmark_ticker=benchmark,
        window=window,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Ang, Chen & Xing (2006) Downside Beta & Semivariance Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Lookback Window: {receipt.lookback_window}D)")
    print(f"  Crash Sensitivity Tier:       {receipt.crash_sensitivity_tier}")
    print("-" * 80)
    print("  Asymmetric Beta Attributions:")
    print(f"    Standard CAPM Beta:         {receipt.capm_beta:>8.2f} (Unconditional Market Co-Movement)")
    print(f"    Downside Beta (Beta^-):     {receipt.downside_beta:>8.2f} (Down-Market Co-Movement: r_m < mean)")
    print(f"    Upside Beta (Beta^+):       {receipt.upside_beta:>8.2f} (Up-Market Co-Movement: r_m > mean)")
    print(f"    Beta Asymmetry Spread:      {receipt.beta_asymmetry_spread:>+8.2f} (Delta Beta = Beta^- - Beta^+)")
    print("-" * 80)
    print("  Realized Semivariance Decomposition (Annualized):")
    print(f"    Total Realized Volatility:  {receipt.annualized_total_vol_pct:>6.2f}% Ann (RV = {receipt.realized_variance:.6f})")
    print(f"    Good Volatility (Upside):   {receipt.annualized_upside_vol_pct:>6.2f}% Ann (RS^+ = {receipt.upside_semivariance:.6f})")
    print(f"    Bad Volatility (Downside):  {receipt.annualized_downside_vol_pct:>6.2f}% Ann (RS^- = {receipt.downside_semivariance:.6f})")
    print(f"    Downside Variance Ratio:    {receipt.downside_variance_ratio_pct:>6.2f}% of Total Variance")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
