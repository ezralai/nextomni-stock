"""Credit intensity, portfolio attribution, and quantitative statistics CLI commands for NextOmni Stock."""

import argparse


def duffie_singleton_command(args: argparse.Namespace) -> None:
    """CLI handler for Duffie & Singleton (1999) Reduced-Form Credit Spread Engine."""
    import json
    from src.analytics.duffie_singleton_credit import (
        calculate_duffie_singleton_credit,
        persist_duffie_singleton_record,
    )

    receipt = calculate_duffie_singleton_credit(
        hazard_rate_h=args.hazard,
        recovery_rate_omega=args.recovery,
        risk_free_rate_r=args.rate,
        maturity_years=args.maturity,
        notional=args.notional,
        ticker=args.ticker,
    )
    persist_duffie_singleton_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"DUFFIE & SINGLETON (1999) REDUCED-FORM CREDIT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Hazard h / Recovery omega:      {receipt.hazard_rate_h * 100:.2f}% / {receipt.recovery_rate_omega * 100:.1f}%")
    print(f"  Credit Spread (h * LGD):        {receipt.credit_spread_s * 100:.2f}% ({receipt.credit_spread_bps:.1f} bps)")
    print(f"  Risk-Free / Adjusted Rate R:    {receipt.risk_free_rate_r * 100:.2f}% / {receipt.adjusted_short_rate * 100:.2f}%")
    print(f"  RMV Price / RT Price:           ${receipt.rmv_bond_price:.4f} / ${receipt.rt_bond_price:.4f}")
    print(f"  Risk-Free Value / CVA:          ${receipt.risk_free_bond_price:.4f} / ${receipt.cva_discount:.4f}")
    print(f"  Survival / Default Prob ({receipt.maturity_years:.1f}y): {receipt.survival_probability * 100:.2f}% / {receipt.default_probability * 100:.2f}%")
    print(f"  Credit Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def fundamental_law_command(args: argparse.Namespace) -> None:
    """CLI handler for Grinold (1989) & Clarke-de Silva-Thorley (2002) Fundamental Law."""
    import json
    from src.analytics.fundamental_law_active import (
        calculate_fundamental_law,
        persist_fundamental_law_record,
    )

    receipt = calculate_fundamental_law(
        information_coefficient_ic=args.ic,
        breadth_br=args.breadth,
        transfer_coefficient_tc=args.tc,
        tracking_error_te=args.te,
        ticker=args.ticker,
    )
    persist_fundamental_law_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"FUNDAMENTAL LAW OF ACTIVE MANAGEMENT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  IC / Breadth (BR):              {receipt.information_coefficient_ic:+.4f} / {receipt.breadth_br:.1f}")
    print(f"  Transfer Coefficient (TC):      {receipt.transfer_coefficient_tc:.2f} (Eff BR: {receipt.effective_breadth:.1f}, -{receipt.breadth_loss_pct * 100:.1f}%)")
    print(f"  Unconstrained / Constrained IR: {receipt.unconstrained_ir:.3f} / {receipt.constrained_ir:.3f}")
    print(f"  Tracking Error (TE):            {receipt.tracking_error_te * 100:.2f}%")
    print(f"  Constrained Alpha / Drag:       {receipt.constrained_alpha * 100:+.2f}% / {receipt.constraint_alpha_drag * 100:+.2f}%")
    print(f"  Active Skill Regime:            {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def jorion_bayes_stein_command(args: argparse.Namespace) -> None:
    """CLI handler for Philippe Jorion (1986) Bayes-Stein Shrinkage Engine."""
    import json
    from src.analytics.jorion_bayes_stein import (
        build_synthetic_asset_moments,
        calculate_jorion_bayes_stein,
        persist_jorion_bayes_stein_record,
    )

    means, cov = build_synthetic_asset_moments(
        n_assets=args.n_assets,
        mean_dispersion=args.disp,
        base_vol=args.vol,
    )
    receipt = calculate_jorion_bayes_stein(
        sample_means=means,
        sample_cov=cov,
        sample_size_t=args.sample_t,
        risk_free_rate_r=args.rf,
        ticker=args.ticker,
    )
    persist_jorion_bayes_stein_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"JORION (1986) BAYES-STEIN SHRINKAGE AUDIT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Assets N / Sample Window T:     {receipt.n_assets} / {receipt.sample_size_t}")
    print(f"  GMV Grand Mean (mu_0) / d^2:    {receipt.gmv_grand_mean_mu0 * 100:.2f}% / {receipt.mahalanobis_d2:.4f}")
    print(f"  Shrinkage Intensity (w_hat):    {receipt.shrinkage_intensity_w * 100:.2f}% (lambda: {receipt.lambda_hyperparam:.2f})")
    print(f"  Mean Dispersion (Sample -> BS): {receipt.mean_dispersion_sample * 100:.2f}% -> {receipt.mean_dispersion_bs * 100:.2f}%")
    print(f"  MLE -> BS Tangency Leverage:    {receipt.mle_gross_leverage:.3f}x -> {receipt.bs_gross_leverage:.3f}x (-{receipt.leverage_reduction_pct * 100:.1f}%)")
    print(f"  Predictive Cov Inflation:       {receipt.cov_inflation_ratio:.4f}x")
    print(f"  Estimation Regime:              {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def modigliani_m2_command(args: argparse.Namespace) -> None:
    """CLI handler for Modigliani & Modigliani (1997) M^2 Risk-Adjusted Performance."""
    import json
    from src.analytics.modigliani_m2_rap import (
        calculate_modigliani_m2,
        persist_modigliani_m2_record,
    )

    receipt = calculate_modigliani_m2(
        portfolio_return_rp=args.rp,
        portfolio_vol_p=args.vol_p,
        benchmark_return_rm=args.rm,
        benchmark_vol_m=args.vol_m,
        risk_free_rate_r=args.rf,
        portfolio_beta=args.beta,
        ticker=args.ticker,
    )
    persist_modigliani_m2_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"MODIGLIANI & MODIGLIANI (1997) M^2 RAP AUDIT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Portfolio Return / Vol:         {receipt.portfolio_return_rp * 100:.2f}% / {receipt.portfolio_vol_p * 100:.2f}% (SR: {receipt.portfolio_sharpe:+.3f})")
    print(f"  Benchmark Return / Vol:         {receipt.benchmark_return_rm * 100:.2f}% / {receipt.benchmark_vol_m * 100:.2f}% (SR: {receipt.benchmark_sharpe:+.3f})")
    print(f"  Risk-Match Leverage / Cash:     {receipt.leverage_ratio:.3f}x / {receipt.cash_or_margin_weight * 100:+.2f}%")
    print(f"  M^2 Return / Alpha vs Rm:       {receipt.m2_return * 100:.2f}% / {receipt.m2_alpha_bps:+.1f} bps")
    print(f"  Jensen Alpha / Appraisal AR:    {receipt.jensen_alpha * 100:+.2f}% / {receipt.appraisal_ratio:+.3f}")
    print(f"  Treynor-Black Combined Sharpe:  {receipt.treynor_black_sharpe:.3f}")
    print(f"  Performance Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def malkiel_duration_command(args: argparse.Namespace) -> None:
    """CLI handler for Macaulay (1938) & Malkiel (1962) Bond Duration & Convexity Engine."""
    import json
    from src.analytics.malkiel_bond_duration import (
        calculate_malkiel_bond_duration,
        persist_malkiel_duration_record,
    )

    receipt = calculate_malkiel_bond_duration(
        coupon_rate=args.coupon,
        yield_to_maturity=args.ytm,
        maturity_years=args.maturity,
        compounding_freq=args.freq,
        shock_bps=args.shock_bps,
        par_value=args.par,
        ticker=args.ticker,
    )
    persist_malkiel_duration_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"MACAULAY & MALKIEL (1962) BOND DURATION AUDIT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Par / Coupon / YTM / Maturity:  ${receipt.par_value:.2f} / {receipt.coupon_rate * 100:.2f}% / {receipt.yield_to_maturity * 100:.2f}% / {receipt.maturity_years:.1f}y ({receipt.compounding_freq}x)")
    print(f"  Bond Clean Price / Status:      ${receipt.bond_price:.4f} ({receipt.par_status})")
    print(f"  Macaulay / Modified Duration:   {receipt.macaulay_duration:.4f}y / {receipt.modified_duration:.4f}y (DV01: ${receipt.dv01:.4f})")
    print(f"  Exact Analytical Convexity:     {receipt.convexity:.4f}")
    print(f"  Shock (+/-{receipt.shock_bps:.0f} bps) Cut/Hike:   +${receipt.exact_gain_on_cut:.4f} / -${receipt.exact_loss_on_hike:.4f}")
    print(f"  Malkiel Convexity Asymmetry:    +${receipt.malkiel_convexity_asymmetry:.4f}")
    print(f"  Duration Regime:                {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def brown_goetzmann_command(args: argparse.Namespace) -> None:
    """CLI handler for BGIR (1992) Survivorship Bias & Attrition Engine."""
    import json
    from src.analytics.brown_goetzmann_survivorship import (
        calculate_survivorship_bias,
        persist_brown_goetzmann_record,
    )

    receipt = calculate_survivorship_bias(
        true_universe_mean=args.mu,
        true_universe_vol=args.vol,
        liquidation_cutoff_c=args.cutoff,
        horizon_years=args.horizon,
        risk_free_rate_r=args.rf,
        ticker=args.ticker,
    )
    persist_brown_goetzmann_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"BROWN, GOETZMANN, IBBOTSON & ROSS (1992) SURVIVORSHIP RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  True Universe Mean / Vol:       {receipt.true_universe_mean * 100:.2f}% / {receipt.true_universe_vol * 100:.2f}% (SR: {receipt.true_universe_sharpe:+.3f})")
    print(f"  Cutoff c / Annual Surv Rate:    {receipt.liquidation_cutoff_c * 100:+.2f}% / {receipt.annual_survival_prob * 100:.2f}% ({receipt.horizon_years:.0f}y Surv: {receipt.multiyear_survival_prob * 100:.2f}%)")
    print(f"  Survivorship Return Bias:       +{receipt.survivorship_return_bias * 100:.2f}% (+{receipt.survivorship_bias_bps:.1f} bps)")
    print(f"  Observed Survivor Mean / Vol:   {receipt.observed_survivor_mean * 100:.2f}% / {receipt.observed_survivor_vol * 100:.2f}%")
    print(f"  Apparent Sharpe / Inflation:    {receipt.apparent_survivor_sharpe:+.3f} (+{receipt.sharpe_bias_delta:.3f})")
    print(f"  Attrition Regime:               {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def sharpe_style_command(args: argparse.Namespace) -> None:
    """CLI handler for William F. Sharpe (1992) Returns-Based Style Analysis."""
    import json
    from src.analytics.sharpe_style_analysis import (
        build_synthetic_style_returns,
        calculate_sharpe_style_analysis,
        persist_sharpe_style_record,
    )

    raw_w = [args.w_value, args.w_growth, args.w_small, args.w_bond]
    total_w = sum(raw_w)
    if total_w <= 0.0:
        raise ValueError("Sum of style weights must be strictly positive.")
    norm_w = [w / total_w for w in raw_w]

    rp, factors, names = build_synthetic_style_returns(
        weights=norm_w,
        n_obs=args.n_obs,
        alpha_ann=args.alpha_ann,
        selection_vol_ann=args.selection_vol,
    )
    receipt = calculate_sharpe_style_analysis(
        portfolio_returns=rp,
        style_returns=factors,
        factor_names=names,
        ticker=args.ticker,
    )
    persist_sharpe_style_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"SHARPE (1992) RETURNS-BASED STYLE ANALYSIS RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Observations / Style Factors:   {receipt.n_obs} / {receipt.n_factors}")
    print(f"  Style R^2 / Selection Share:    {receipt.style_r2 * 100:.2f}% / {receipt.selection_var_share * 100:.2f}%")
    print(f"  Dominant Style Exposure:        {receipt.dominant_style} ({receipt.dominant_weight * 100:.1f}%)")
    print(f"  Style Allocation Weights:       " + ", ".join(f"{k}={v*100:.1f}%" for k, v in receipt.style_weights.items()))
    print(f"  Selection Alpha / TE / IR:      {receipt.selection_alpha_ann * 100:+.2f}% / {receipt.selection_te_ann * 100:.2f}% / {receipt.selection_ir:+.3f}")
    print(f"  Style Regime:                   {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def market_timing_command(args: argparse.Namespace) -> None:
    """CLI handler for Treynor-Mazuy (1966) & Henriksson-Merton (1981) Market Timing."""
    import json
    from src.analytics.market_timing_convexity import (
        build_synthetic_timing_returns,
        calculate_market_timing,
        persist_market_timing_record,
    )

    rp, rm = build_synthetic_timing_returns(
        beta_down=args.beta_down,
        gamma_hm=args.gamma_hm,
        alpha_ann=args.alpha_ann,
        n_obs=args.n_obs,
        noise_vol_ann=args.noise_vol,
    )
    receipt = calculate_market_timing(
        portfolio_returns=rp,
        market_returns=rm,
        risk_free_annual=args.rf,
        ticker=args.ticker,
    )
    persist_market_timing_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"TREYNOR-MAZUY & HENRIKSSON-MERTON MARKET TIMING RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Observations / Risk-Free Rate:  {receipt.n_obs} / {receipt.risk_free_annual * 100:.2f}%")
    print(f"  HM Bear / Bull Beta:            {receipt.hm_beta_down:.3f} / {receipt.hm_beta_up:.3f} (Spread: {receipt.bull_bear_beta_spread:+.3f})")
    print(f"  HM Option Timing gamma / t:     {receipt.hm_gamma:+.4f} / {receipt.hm_gamma_tstat:+.2f} (R^2: {receipt.hm_r2 * 100:.1f}%)")
    print(f"  TM Quadratic gamma / t:         {receipt.tm_gamma:+.3f} / {receipt.tm_gamma_tstat:+.2f} (R^2: {receipt.tm_r2 * 100:.1f}%)")
    print(f"  Annualized Selection Alpha:     TM {receipt.tm_alpha_ann * 100:+.2f}% / HM {receipt.hm_alpha_ann * 100:+.2f}%")
    print(f"  Timing Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def kelly_growth_command(args: argparse.Namespace) -> None:
    """CLI handler for Kelly (1956) & Thorp (1997) Fractional Kelly Log-Wealth Growth."""
    import json
    from src.analytics.kelly_growth_criterion import (
        calculate_kelly_growth,
        persist_kelly_growth_record,
    )

    receipt = calculate_kelly_growth(
        expected_return_annual=args.mu,
        volatility_annual=args.vol,
        risk_free_annual=args.rf,
        kelly_fraction=args.kelly_fraction,
        drawdown_threshold=args.drawdown_threshold,
        ticker=args.ticker,
    )
    persist_kelly_growth_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"KELLY (1956) & THORP (1997) FRACTIONAL KELLY GROWTH RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Drift mu / Vol sigma / Rf:      {receipt.expected_return_annual * 100:.2f}% / {receipt.volatility_annual * 100:.2f}% / {receipt.risk_free_annual * 100:.2f}% (SR {receipt.sharpe_ratio:+.2f})")
    print(f"  Full Kelly f* / Applied f:      {receipt.full_kelly_fraction * 100:.2f}% / {receipt.applied_fraction * 100:.2f}% (k={receipt.kelly_multiplier:.2f}x)")
    print(f"  Half-Kelly / Ruin Boundary:     {receipt.half_kelly_fraction * 100:.2f}% / {receipt.double_kelly_ruin_fraction * 100:.2f}%")
    print(f"  Applied / Optimal Log-Growth:   {receipt.applied_growth_ann * 100:+.2f}% / {receipt.full_kelly_growth_ann * 100:+.2f}% (Eff {receipt.growth_efficiency_ratio * 100:.1f}%)")
    print(f"  Variance Reduction / P(DD):     {receipt.variance_reduction_ratio * 100:.1f}% / {receipt.drawdown_exceedance_prob * 100:.2f}% (at {receipt.drawdown_threshold * 100:.0f}% DD)")
    print(f"  Growth Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def lo_mackinlay_vr_command(args: argparse.Namespace) -> None:
    """CLI handler for Lo & MacKinlay (1988) Heteroskedasticity-Robust Variance Ratio."""
    import json
    from src.analytics.lo_mackinlay_variance_ratio import (
        build_synthetic_vr_prices,
        calculate_lo_mackinlay_variance_ratio,
        persist_variance_ratio_record,
    )

    prices = build_synthetic_vr_prices(
        rho=args.rho,
        n_obs=args.n_obs,
        vol_daily=args.vol_daily,
        heteroskedastic=args.heteroskedastic,
    )
    receipt = calculate_lo_mackinlay_variance_ratio(
        prices=prices,
        lag_q=args.lag,
        ticker=args.ticker,
    )
    persist_variance_ratio_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"LO & MACKINLAY (1988) VARIANCE RATIO RECEIPT — {receipt.ticker} (q={receipt.lag_q})")
    print("=" * 80)
    print(f"  Returns N / Lag Horizon q:      {receipt.n_returns} / {receipt.lag_q}")
    print(f"  Variance Ratio VR(q) / Excess:  {receipt.variance_ratio:.4f} / {receipt.excess_variance_ratio:+.4f}")
    print(f"  Homoskedastic z(q) / p-val:     {receipt.z_stat_homoskedastic:+.3f} / {receipt.p_value_homoskedastic:.4f}")
    print(f"  Robust z*(q) / p-val (ARCH):    {receipt.z_stat_heteroskedastic:+.3f} / {receipt.p_value_heteroskedastic:.4f}")
    print(f"  Phi(q) / Phi*(q):               {receipt.phi_homoskedastic:.6f} / {receipt.phi_heteroskedastic:.6f}")
    print(f"  Random-Walk Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def grs_test_command(args: argparse.Namespace) -> None:
    """CLI handler for Gibbons, Ross & Shanken (1989) Multivariate GRS F-Test."""
    import json
    from src.analytics.gibbons_ross_shanken import (
        build_synthetic_grs_returns,
        calculate_grs_test,
        persist_grs_record,
    )

    assets, factors = build_synthetic_grs_returns(
        n_obs=args.n_obs,
        n_assets=args.n_assets,
        n_factors=args.n_factors,
        alpha_ann_level=args.alpha_ann,
        idio_vol_ann=args.idio_vol,
    )
    receipt = calculate_grs_test(assets, factors, ticker=args.ticker)
    persist_grs_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"GIBBONS, ROSS & SHANKEN (1989) GRS MULTIVARIATE EFFICIENCY RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Panel Shape (T / N / K):        {receipt.n_obs} / {receipt.n_assets} / {receipt.n_factors} (df: {receipt.df_num}, {receipt.df_den})")
    print(f"  GRS F-Statistic / p-value:      {receipt.grs_f_stat:.4f} / {receipt.grs_p_value:.6f}")
    print(f"  Factor / Combined Ann. Sharpe:  {receipt.factor_sharpe_ann:.3f} / {receipt.combined_sharpe_ann:.3f}")
    print(f"  Daily Sharpe^2 Spanning Gap:    {receipt.sharpe_spanning_gap_sq:.6f} (Mean |alpha| ann: {receipt.mean_abs_alpha_ann * 100:.2f}%)")
    print(f"  Efficiency Regime:              {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def jobson_korkie_command(args: argparse.Namespace) -> None:
    """CLI handler for Jobson & Korkie (1981) & Memmel (2003) Paired Sharpe Equality Test."""
    import json
    from src.analytics.jobson_korkie_memmel import (
        build_synthetic_paired_returns,
        calculate_jobson_korkie_memmel,
        persist_sharpe_comparison_record,
    )

    ra, rb = build_synthetic_paired_returns(
        n_obs=args.n_obs,
        sharpe_a_ann=args.sr_a,
        sharpe_b_ann=args.sr_b,
        correlation=args.rho,
        risk_free_annual=args.rf,
    )
    receipt = calculate_jobson_korkie_memmel(
        returns_a=ra,
        returns_b=rb,
        risk_free_annual=args.rf,
        ticker_a=args.ticker_a,
        ticker_b=args.ticker_b,
    )
    persist_sharpe_comparison_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"JOBSON & KORKIE (1981) / MEMMEL (2003) SHARPE EQUALITY — {receipt.ticker_a} vs {receipt.ticker_b}")
    print("=" * 80)
    print(f"  Sessions N / Risk-Free Rate:    {receipt.n_obs} / {receipt.risk_free_annual * 100:.2f}%")
    print(f"  Ann. Sharpe A / B / Diff:       {receipt.sharpe_a_ann:+.3f} / {receipt.sharpe_b_ann:+.3f} ({receipt.sharpe_diff_ann:+.3f})")
    print(f"  Correlation rho:                {receipt.correlation:.4f}")
    print(f"  Memmel z_JKM / p-value:         {receipt.z_stat:+.4f} / {receipt.p_value:.6f}")
    print(f"  95% CI Ann. Sharpe Diff:        [{receipt.ci_95_low_ann:+.3f}, {receipt.ci_95_high_ann:+.3f}]")
    print(f"  Equality Verdict:               {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def hurst_exponent_command(args: argparse.Namespace) -> None:
    """CLI handler for Hurst (1951) & Peters (1994) Rescaled Range (R/S) Engine."""
    import json
    from src.analytics.hurst_fractal_persistence import (
        build_synthetic_fractional_prices,
        calculate_hurst_exponent,
        persist_hurst_record,
    )

    prices = build_synthetic_fractional_prices(
        hurst_target=args.hurst_target,
        n_obs=args.n_obs,
        vol_daily=args.vol_daily,
    )
    receipt = calculate_hurst_exponent(
        prices=prices,
        min_window=args.min_window,
        ticker=args.ticker,
    )
    persist_hurst_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"HURST (1951) & PETERS (1994) R/S FRACTAL PERSISTENCE RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Returns N / Scaling Windows:    {receipt.n_returns} / {receipt.n_windows}")
    print(f"  Classical R/S H / RW Bias:      {receipt.hurst_classical:.4f} / {receipt.hurst_random_walk_bias:.4f}")
    print(f"  Anis-Lloyd Corrected H_adj:     {receipt.hurst_corrected:.4f} (R^2: {receipt.scaling_r2 * 100:.2f}%)")
    print(f"  Fractal Dimension D / Corr C:   {receipt.fractal_dimension:.4f} / {receipt.implied_correlation:+.4f}")
    print(f"  Memory Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def max_diversification_command(args: argparse.Namespace) -> None:
    """CLI handler for Choueifaty & Coignard (2008) Maximum Diversification Engine."""
    import json
    from src.analytics.choueifaty_diversification import (
        build_synthetic_correlation_cov,
        calculate_maximum_diversification,
        persist_diversification_record,
    )

    cov = build_synthetic_correlation_cov(
        n_assets=args.n_assets,
        base_corr=args.corr,
    )
    receipt = calculate_maximum_diversification(cov, ticker=args.ticker)
    persist_diversification_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"CHOUEIFATY & COIGNARD (2008) MAXIMUM DIVERSIFICATION RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Assets / Active Holdings:       {receipt.n_assets} / {receipt.n_active_holdings} (Max Wt {receipt.max_weight * 100:.1f}%)")
    print(f"  Diversification Ratio DR(MDP):  {receipt.dr_mdp:.4f} (EW: {receipt.dr_equal_weight:.4f}, GMV: {receipt.dr_min_variance:.4f})")
    print(f"  Effective Independent Bets:     {receipt.effective_independent_bets:.3f} (Benefit: {receipt.diversification_benefit_pct * 100:.1f}%)")
    print(f"  MDP Vol / EW Vol / Spread:      {receipt.mdp_volatility * 100:.2f}% / {receipt.equal_weight_volatility * 100:.2f}% / {receipt.active_correlation_spread:.6f}")
    print(f"  Diversification Regime:         {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def brinson_attribution_command(args: argparse.Namespace) -> None:
    """CLI handler for Brinson, Hood & Beebower (1986) / Fachler Attribution."""
    import json
    from src.analytics.brinson_attribution import (
        calculate_brinson_attribution,
        persist_brinson_record,
    )

    wb = [0.35, 0.30, 0.20, 0.15]
    wp = [0.45, 0.25, 0.20, 0.10]
    rb = [0.12, 0.08, 0.04, 0.09]
    rp = [rb[0] + args.active_alpha, rb[1] + 0.005, rb[2] - 0.005, rb[3] + 0.010]
    sectors = ["Tech_Growth", "Core_Equity", "Defensive_Val", "Quality_Tilt"]

    receipt = calculate_brinson_attribution(wp, wb, rp, rb, sector_names=sectors, ticker=args.ticker)
    persist_brinson_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"BRINSON, HOOD & BEEBOWER (1986) RETURN ATTRIBUTION RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Portfolio / Benchmark Return:   {receipt.portfolio_return * 100:+.2f}% / {receipt.benchmark_return * 100:+.2f}% (Active: {receipt.active_return * 100:+.2f}%)")
    print(f"  Allocation / Selection / Inter: {receipt.allocation_effect * 100:+.2f}% / {receipt.selection_effect * 100:+.2f}% / {receipt.interaction_effect * 100:+.2f}%")
    print(f"  Total Selection / Top Sector:   {receipt.total_selection_effect * 100:+.2f}% / {receipt.top_driver_sector}")
    print(f"  Attribution Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
