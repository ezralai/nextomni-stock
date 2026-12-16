"""Feature engineering and quantitative evaluation CLI commands for NextOmni Stock.

Extracted from src/cli.py to keep core feature (microstructure, VPIN toxicity,
wavelet denoising, fractional differentiation, mRMR) and evaluation (CRPS,
Deflated Sharpe Ratio, CPCV) commands modular while preserving 100% CLI and
monkeypatch backward compatibility via re-exports in src/cli.py.
"""

import argparse
import json
import math

from src.security.validators import validate_ticker


def liquidity_report_command(args: argparse.Namespace) -> None:
    """Evaluate market microstructure liquidity and price impact diagnostics."""
    from src.data.db import get_observations
    from src.features.microstructure import evaluate_liquidity_profile

    ticker = validate_ticker(args.ticker)
    window = int(args.window) if getattr(args, "window", None) else 21

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observations found for {ticker}. Please synchronize data first.\n")
        return

    receipt = evaluate_liquidity_profile(df_obs, ticker=ticker, window=window)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 70)
    print("  NextOmni Stock: Market Microstructure & Liquidity Profile")
    print("=" * 70)
    print(f"  Ticker Symbol:             {receipt.ticker}")
    print(f"  Sample Size:               {receipt.sample_size} sessions")
    print(f"  Latest Corwin-Schultz Sprd:{receipt.latest_corwin_schultz_spread_pct:>6.2f}%")
    print(f"  Mean Corwin-Schultz Spread:{receipt.mean_corwin_schultz_spread_pct:>6.2f}%")
    print(f"  Latest Amihud Illiquidity: {receipt.latest_amihud_illiq:>7.4f}")
    print(f"  Mean Amihud Illiquidity:   {receipt.mean_amihud_illiq:>7.4f}")
    print(f"  Mean Daily Turnover:       ${receipt.mean_dollar_volume:>13,.0f}")
    print(f"  Liquidity Regime:          {receipt.liquidity_regime}")
    print(f"  Summary:                   {receipt.summary}")
    print("=" * 70 + "\n")


def crps_eval_command(args: argparse.Namespace) -> None:
    """Evaluate probabilistic forecasts using proper scoring rules (CRPS, Pinball Loss, Winkler Score)."""
    from src.data.db import get_predictions
    from src.evaluation.probabilistic import evaluate_probabilistic_forecasts

    ticker = validate_ticker(args.ticker) if getattr(args, "ticker", None) else None
    horizon = int(args.horizon) if getattr(args, "horizon", None) else None
    model_family = getattr(args, "model", None)

    preds_df = get_predictions(ticker=ticker)
    if preds_df.empty:
        msg = "No predictions recorded in database" + (f" for {ticker}" if ticker else "")
        print(f"\nError: {msg}.\n")
        return

    receipt = evaluate_probabilistic_forecasts(
        preds_df,
        horizon_sessions=horizon,
        model_family=model_family,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 75)
    print("  NextOmni Stock: Probabilistic Forecast Quality & CRPS Scorecard")
    print("=" * 75)
    if receipt.ticker:
        print(f"  Ticker Filter:             {receipt.ticker}")
    if receipt.horizon_sessions:
        print(f"  Horizon Filter:            {receipt.horizon_sessions} sessions")
    if receipt.model_family:
        print(f"  Model Family Filter:       {receipt.model_family}")
    print(f"  Sample Reconciled Folds:   {receipt.sample_size}")
    print("-" * 75)
    print(f"  Continuous Ranked Prob (CRPS): {receipt.mean_crps:>8.4f}  (Proper continuous scoring rule)")
    print(f"  Mean Absolute Error (MAE):     {receipt.mean_mae:>8.4f}  (Deterministic point baseline)")
    print(f"  Quantile Pinball Loss (10%):   {receipt.mean_pinball_loss_q10:>8.4f}  (Downside tail risk loss)")
    print(f"  Quantile Pinball Loss (50%):   {receipt.mean_pinball_loss_q50:>8.4f}  (Median check loss)")
    print(f"  Quantile Pinball Loss (90%):   {receipt.mean_pinball_loss_q90:>8.4f}  (Upside tail opportunity loss)")
    print(f"  Winkler Sharpness (80% CI):    {receipt.mean_winkler_score_80:>8.4f}  (Width + breach penalty)")
    print(f"  Empirical 80% Coverage:        {receipt.empirical_coverage_80_pct:>7.2f}%")
    print("-" * 75)
    print(f"  Summary: {receipt.summary}")
    print("=" * 75 + "\n")


def toxicity_report_command(args: argparse.Namespace) -> None:
    """Audit order flow toxicity and Volume-Synchronized Probability of Toxicity (VPIN)."""
    from src.data.db import get_observations
    from src.features.toxicity import evaluate_flow_toxicity

    ticker = validate_ticker(args.ticker)
    window = int(args.window) if getattr(args, "window", None) else 20

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observations found for {ticker}. Please synchronize data first.\n")
        return

    receipt = evaluate_flow_toxicity(df_obs, ticker=ticker, window=window)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 75)
    print("  NextOmni Stock: Order Flow Toxicity & VPIN Microstructure Audit")
    print("=" * 75)
    print(f"  Ticker Symbol:             {receipt.ticker}")
    print(f"  Sample Size:               {receipt.sample_sessions} sessions")
    print(f"  Observation Window:        {receipt.window} sessions")
    print("-" * 75)
    print(f"  Latest VPIN:               {receipt.latest_vpin * 100:>6.2f}%")
    print(f"  Trailing Mean VPIN:        {receipt.mean_vpin * 100:>6.2f}%")
    print(f"  Historical Peak VPIN:      {receipt.max_vpin * 100:>6.2f}%")
    print("-" * 75)
    print(f"  Latest Volume Initiation:  {receipt.latest_buyer_volume_pct:.1f}% Buyer / {receipt.latest_seller_volume_pct:.1f}% Seller")
    print(f"  Toxicity Flow Regime:      {receipt.toxicity_regime}")
    print("-" * 75)
    print(f"  Summary: {receipt.summary}")
    print("=" * 75 + "\n")


def wavelet_denoise_command(args: argparse.Namespace) -> None:
    """Evaluate multiscale wavelet multiresolution decomposition and adaptive denoising."""
    from src.data.db import get_observations
    from src.features.wavelet import evaluate_wavelet_profile

    ticker = validate_ticker(args.ticker)
    levels = int(args.levels) if getattr(args, "levels", None) else 3

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    receipt = evaluate_wavelet_profile(df=df_obs, ticker=ticker, levels=levels)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Multiscale Wavelet Denoising & Energy Scalogram Engine")
    print("=" * 80)
    print(f"  Security / Ticker:         {receipt.ticker}")
    print(f"  Sample History:            {receipt.sample_sessions} sessions")
    print(f"  MODWT Decomposition Depth: {receipt.levels} octave levels (Haar shift-invariant)")
    print(f"  Estimated Noise (σ_hat):   ${receipt.noise_sigma_hat:.4f}")
    print(f"  Universal Threshold (λ):   ${receipt.universal_threshold:.4f} (VisuShrink)")
    print(f"  Signal-to-Noise Ratio:     {receipt.snr_db:.2f} dB")
    print("-" * 80)
    print(f"  Latest Settlement Price:   ${receipt.latest_raw_price:.2f}")
    print(f"  Denoised Jump-Clean Trend: ${receipt.latest_denoised_price:.2f}")
    print(f"  Noise Spike Deviation:     {receipt.price_deviation_pct:+.2f}%")
    print(f"  Timescale Energy Regime:   {receipt.dominant_scale_regime}")
    print("-" * 80)
    print("  Multiscale Wavelet Energy Scalogram:")
    for scale_lbl, share_pct in receipt.energy_shares_pct.items():
        print(f"    - {scale_lbl:<20}: {share_pct:>6.2f}% of detail variance")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):       {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def fracdiff_command(args: argparse.Namespace) -> None:
    """Evaluate memory-preserving fractional differentiation and minimal stationary order d*."""
    from src.data.db import get_observations
    from src.features.fracdiff import evaluate_fracdiff_profile

    ticker = validate_ticker(args.ticker)
    threshold = float(args.threshold) if getattr(args, "threshold", None) else 1e-4
    target_d = float(args.d) if getattr(args, "d", None) is not None else None
    auto_d = getattr(args, "auto_d", True) if target_d is None else False

    df_obs = get_observations(ticker)
    if df_obs.empty:
        print(f"\nError: No observation history found for {ticker}. Please synchronize first.\n")
        return

    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    prices = df_obs[price_col].dropna()

    receipt = evaluate_fracdiff_profile(
        ticker=ticker,
        prices=prices,
        threshold=threshold,
        auto_d=auto_d,
        target_d=target_d,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Memory-Preserving Fractional Differentiation Engine (FFD)")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample History:               {receipt.sample_sessions} sessions")
    print(f"  Truncation Threshold (tau):   {receipt.threshold:.1e}")
    print(f"  Filter Window Length (l):     {receipt.window_length} sessions")
    print("-" * 80)
    print(f"  Selected Order (d):           {receipt.selected_d:.3f}")
    print(f"  Optimal Stationary Order (d*):{receipt.optimal_d:.3f}")
    print(f"  ADF Test Statistic:           {receipt.adf_stat:.4f} (5% Critical: -2.863)")
    print(f"  ADF p-value:                  {receipt.adf_pvalue:.4f}")
    print(f"  Stationary (p < 0.05):        {'YES' if receipt.is_stationary else 'NO'}")
    print("-" * 80)
    print("  Memory Preservation vs Integer Differencing:")
    print(f"    Memory Retained Correlation rho(P, P^(d)):      {receipt.retained_memory_corr:>+8.4f} ({receipt.retained_memory_corr * 100:.1f}%)")
    print(f"    Integer Diff Memory Correlation rho(P, Delta P): {receipt.raw_to_diff1_corr:>+8.4f} ({receipt.raw_to_diff1_corr * 100:.1f}%)")
    if receipt.is_stationary:
        print(f"    Alpha Retention Advantage:                     {receipt.retained_memory_corr - receipt.raw_to_diff1_corr:>+8.4f} correlation units preserved!")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print("=" * 80 + "\n")


def mrmr_select_command(args: argparse.Namespace) -> None:
    """Execute Minimum Redundancy Maximum Relevance (mRMR) quantitative feature selection."""
    from src.features.mrmr import evaluate_mrmr_profile

    ticker = validate_ticker(args.ticker)
    horizon = int(getattr(args, "horizon", 1))
    n_features = int(getattr(args, "n_features", 5))
    criterion = str(getattr(args, "criterion", "MID")).upper()

    receipt = evaluate_mrmr_profile(
        ticker=ticker,
        horizon_sessions=horizon,
        n_features=n_features,
        criterion=criterion,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Minimum Redundancy Maximum Relevance (mRMR) Feature Selection")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Forecast Horizon:             {receipt.horizon_sessions} trading session(s)")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions")
    print(f"  Optimization Criterion:       {receipt.criterion}")
    print(f"  Candidate Signals:            {receipt.num_candidates} features")
    print(f"  Selected Signals:             {receipt.num_selected} features")
    print("-" * 80)
    print("  Greedy Forward Selection History:")
    print("    Step   Selected Feature          Relevance I(f;y)    Redundancy R(f;S)    mRMR Score")
    for step in receipt.selection_history:
        print(
            f"    {step['step']:<6} {step['feature']:<25} {step['relevance']:>16.4f} "
            f"{step['redundancy']:>20.4f} {step['mrmr_score']:>13.4f}"
        )
    print("-" * 80)
    print("  Collinearity & Redundancy Suppression:")
    print(f"    Mean Candidate Collinearity:  {receipt.mean_candidate_correlation:.4f}")
    print(f"    Mean Selected Collinearity:   {receipt.mean_selected_correlation:.4f}")
    print(f"    Multicollinearity Reduction:  {receipt.redundancy_reduction_pct:+.1f}%")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def deflated_sharpe_command(args: argparse.Namespace) -> None:
    """Evaluate Bailey & López de Prado (2014) Probabilistic & Deflated Sharpe Ratio."""
    from src.data.db import get_observations
    from src.evaluation.deflated_sharpe import evaluate_deflated_sharpe_profile

    ticker = validate_ticker(args.ticker)
    trials = int(getattr(args, "trials", 10))
    benchmark_sr = float(getattr(args, "benchmark_sr", 0.0))
    rf = float(getattr(args, "risk_free_rate", 0.04))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 15:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    if "session_date" in df_obs.columns:
        df_obs = df_obs.sort_values("session_date", ascending=True)
    price_col = "adj_close" if "adj_close" in df_obs.columns else "close"
    ret = df_obs[price_col].astype(float).pct_change(fill_method=None).dropna()

    receipt = evaluate_deflated_sharpe_profile(
        ticker=ticker,
        returns=ret,
        num_trials=trials,
        benchmark_sharpe_ann=benchmark_sr,
        risk_free_rate_ann=rf,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Bailey & López de Prado (2014) Deflated Sharpe Ratio Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Trials Evaluated: {receipt.num_trials})")
    print(f"  Overfitting Status:           {receipt.overfitting_status}")
    print(f"  Statistically Significant:    {'YES (DSR >= 95%)' if receipt.is_statistically_significant else 'NO (Likely Backtest Overfitting)'}")
    print("-" * 80)
    print("  Performance & Statistical Moments:")
    print(f"    Classical Annualized Sharpe:  {receipt.annualized_sharpe_ratio:>8.2f} (Daily SR: {receipt.daily_sharpe_ratio:.4f})")
    print(f"    Skewness (Crash Asymmetry):   {receipt.skewness:>8.2f} (gamma_3)")
    print(f"    Kurtosis (Tail Heaviness):    {receipt.kurtosis:>8.2f} (gamma_4, Normal = 3.0)")
    print("-" * 80)
    print("  Probabilistic & Deflated Sharpe Ratios:")
    print(f"    Benchmark Hurdle Sharpe:      {receipt.benchmark_sharpe_ann:>8.2f} Ann")
    print(f"    Probabilistic Sharpe (PSR):   {receipt.probabilistic_sharpe_ratio * 100:>7.1f}% (Corrected for Skew & Kurtosis)")
    print(f"    Expected Max SR from Trials:  {receipt.expected_max_sharpe_ann:>8.2f} Ann (Null E[max_N SR] under Data Snooping)")
    print(f"    Deflated Sharpe Ratio (DSR):  {receipt.deflated_sharpe_ratio * 100:>7.1f}% (Multiple Testing & Snooping Adjusted)")
    print(f"    Backtest Overfit Probability: {receipt.overfitting_probability_pct:>7.1f}% (1 - DSR)")
    mintr_str = f"{receipt.min_track_record_sessions:.0f} sessions" if not math.isinf(receipt.min_track_record_sessions) else "Infinite (SR <= Benchmark)"
    print(f"    Minimum Track Record Length:  {mintr_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def cpcv_validate_command(args: argparse.Namespace) -> None:
    """Evaluate Marcos López de Prado (2018) Combinatorial Purged & Embargoed Cross-Validation."""
    from src.data.db import get_observations
    from src.evaluation.cpcv import evaluate_cpcv_profile

    ticker = validate_ticker(args.ticker)
    horizon = int(getattr(args, "horizon", 1))
    groups = int(getattr(args, "groups", 6))
    test_groups = int(getattr(args, "test_groups", 2))
    embargo = float(getattr(args, "embargo", 0.01))

    df_obs = get_observations(ticker)
    if df_obs.empty or len(df_obs) < 80:
        print(f"\nError: Insufficient observation history for {ticker}. Synchronize ticker first.\n")
        return

    receipt = evaluate_cpcv_profile(
        ticker=ticker,
        df=df_obs,
        horizon_sessions=horizon,
        num_groups=groups,
        test_groups=test_groups,
        embargo_pct=embargo,
    )

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Marcos López de Prado (2018) CPCV & PBO Validation Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Observations:          {receipt.sample_sessions} sessions (Horizon: {receipt.horizon_sessions}D)")
    print(f"  Combinatorial Topology:       N = {receipt.num_groups} Groups, k = {receipt.test_groups} Test Groups")
    print(f"  Folds Evaluated:              C({receipt.num_groups}, {receipt.test_groups}) = {receipt.num_folds} Purged Folds ({receipt.num_paths} Complete Paths)")
    print(f"  Leakage Protection:           Embargo = {receipt.embargo_sessions} sessions, Mean Purged = {receipt.mean_purged_sessions_per_fold:.1f} sessions/fold")
    print(f"  CPCV Overfitting Status:      {receipt.cpcv_status}")
    print("-" * 80)
    print("  Out-of-Sample Performance Benchmarking:")
    print(f"    Model MAE:                  {receipt.mean_model_mae:>8.4f}")
    print(f"    Baseline Persistence MAE:   {receipt.mean_baseline_mae:>8.4f}")
    print(f"    MAE Outperformance:         {receipt.mae_improvement_pct:>+7.2f}%")
    print(f"    Directional Accuracy:       {receipt.directional_accuracy_pct:>7.2f}%")
    print("-" * 80)
    print("  Combinatorial Path Sharpe Distribution & PBO:")
    print(f"    Mean OOS Sharpe Ratio:      {receipt.mean_oos_sharpe_ratio:>8.2f}")
    print(f"    Sharpe Dispersion [Min,Max]:[{receipt.min_oos_sharpe_ratio:.2f}, {receipt.max_oos_sharpe_ratio:.2f}]")
    print(f"    Prob. Backtest Overfit(PBO):{receipt.probability_of_backtest_overfitting_pct:>7.1f}%")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
