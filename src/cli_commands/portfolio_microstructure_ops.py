"""Portfolio construction, fixed-income curves, and stochastic volatility CLI commands for NextOmni Stock."""

import argparse


def copeland_galai_command(args: argparse.Namespace) -> None:
    """CLI handler for Copeland & Galai (1983) Option-Theoretic Bid-Ask Spread."""
    import json
    from src.analytics.copeland_galai_spread import (
        calculate_copeland_galai_spread,
        persist_copeland_galai_record,
    )

    receipt = calculate_copeland_galai_spread(
        spot_price=args.spot,
        volatility_annual=args.vol,
        informed_prob=args.informed_prob,
        quote_life_years=args.quote_days / 252.0,
        ticker=args.ticker,
    )
    persist_copeland_galai_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"COPELAND & GALAI (1983) BID-ASK SPREAD EQUILIBRIUM — {receipt.ticker}")
    print("=" * 80)
    print(f"  Spot / Ann Vol / Informed pi_I: ${receipt.spot_price:.2f} / {receipt.volatility_annual * 100:.1f}% / {receipt.informed_prob * 100:.1f}%")
    print(f"  Equilibrium Bid / Ask Quotes:   ${receipt.bid_price:.4f} / ${receipt.ask_price:.4f}")
    print(f"  Equilibrium Spread / bps:       ${receipt.equilibrium_spread:.4f} ({receipt.spread_bps:.2f} bps)")
    print(f"  Informed Call / Put Value:      ${receipt.informed_call_value:.4f} / ${receipt.informed_put_value:.4f} (Residual: {receipt.equilibrium_residual:.2e})")
    print(f"  Sensitivity per +1% pi_I:       +{receipt.spread_sensitivity_per_1pct_pi:.2f} bps")
    print(f"  Microstructure Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def erc_portfolio_command(args: argparse.Namespace) -> None:
    """CLI handler for Maillard, Roncalli & Teiletche (2010) / Spinu (2013) ERC."""
    import json
    from src.analytics.maillard_erc_portfolio import (
        build_synthetic_erc_cov,
        calculate_erc_portfolio,
        persist_erc_record,
    )

    vols = [0.10 + 0.05 * i for i in range(args.n_assets)]
    cov = build_synthetic_erc_cov(vols=vols, base_corr=args.corr)
    receipt = calculate_erc_portfolio(cov, ticker=args.ticker)
    persist_erc_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"MAILLARD, RONCALLI & TEILETCHE (2010) ERC RISK PARITY — {receipt.ticker}")
    print("=" * 80)
    print(f"  Assets / Effective Risk Bets:   {receipt.n_assets} / {receipt.effective_risk_bets:.4f} (DR: {receipt.diversification_ratio:.3f})")
    print(f"  ERC / EW / InvVol Volatility:   {receipt.erc_volatility * 100:.2f}% / {receipt.equal_weight_volatility * 100:.2f}% / {receipt.inverse_vol_volatility * 100:.2f}%")
    print(f"  Max Risk-Budget Error / HHI:    {receipt.max_risk_budget_error:.2e} / {receipt.weight_herfindahl:.4f}")
    print(f"  Parity Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def var_backtest_command(args: argparse.Namespace) -> None:
    """Run Kupiec (1995) POF & Christoffersen (1998) Conditional Coverage VaR Backtest."""
    import json
    from dataclasses import asdict
    from src.analytics.kupiec_christoffersen_var import (
        build_synthetic_var_series,
        calculate_var_backtest,
        persist_var_backtest_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    alpha = float(getattr(args, "alpha", 0.05))
    n_obs = int(getattr(args, "n_obs", 250))
    mode = str(getattr(args, "mode", "calibrated"))

    returns, var_forecasts = build_synthetic_var_series(
        n_obs=n_obs,
        alpha=alpha,
        mode=mode,
    )
    receipt = calculate_var_backtest(
        returns=returns,
        var_forecasts=var_forecasts,
        alpha=alpha,
        ticker=ticker,
    )
    persist_var_backtest_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🛡️ Kupiec (1995) & Christoffersen (1998) VaR Backtest [{receipt.ticker}]"
        f"\n  N={receipt.n_obs} | α={receipt.alpha_target:.4f} | "
        f"Exceptions={receipt.n_exceptions} (Exp={receipt.expected_exceptions:.2f}) | "
        f"FailRate={receipt.empirical_failure_rate:.4f}"
        f"\n  π₀₁={receipt.pi_01_after_ok:.4f} | π₁₁={receipt.pi_11_after_breach:.4f}"
        f"\n  LR_uc={receipt.lr_uc:.4f} (p={receipt.p_value_uc:.4f}) | "
        f"LR_ind={receipt.lr_ind:.4f} (p={receipt.p_value_ind:.4f}) | "
        f"LR_cc={receipt.lr_cc:.4f} (p={receipt.p_value_cc:.4f})"
        f"\n  Basel Zone={receipt.basel_zone} | Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def bdt_lattice_command(args: argparse.Namespace) -> None:
    """Run Black-Derman-Toy (1990) Lognormal Short-Rate Binomial Lattice Calibration."""
    import json
    from dataclasses import asdict
    from src.analytics.black_derman_toy_lattice import (
        build_synthetic_yield_curve,
        calibrate_bdt_lattice,
        persist_bdt_lattice_record,
    )

    ticker = str(getattr(args, "ticker", "UST")).strip().upper()
    n_steps = int(getattr(args, "steps", 8))
    base_rate = float(getattr(args, "base_rate", 0.04))
    slope_bps = float(getattr(args, "slope_bps", 120.0))
    vol = float(getattr(args, "vol", 0.16))
    call_price = float(getattr(args, "call_price", 100.0))

    curve = build_synthetic_yield_curve(
        n_steps=n_steps,
        base_rate=base_rate,
        slope_bps=slope_bps,
    )
    receipt = calibrate_bdt_lattice(
        spot_rates=curve,
        volatilities=vol,
        dt=1.0,
        coupon_rate=base_rate + 0.01,
        call_price=call_price,
        ticker=ticker,
    )
    persist_bdt_lattice_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🌲 Black-Derman-Toy (1990) Short-Rate Lattice [{receipt.ticker}]"
        f"\n  Steps={receipt.n_steps} (dt={receipt.dt:.2f}y) | r0={receipt.short_rate_initial*100:.2f}% | "
        f"Slope={receipt.curve_slope_bps:+.1f} bps | Vol={receipt.volatility*100:.1f}%"
        f"\n  Terminal Rate Fan: [{receipt.terminal_rate_low*100:.2f}%, "
        f"{receipt.terminal_rate_median*100:.2f}%, {receipt.terminal_rate_high*100:.2f}%]"
        f"\n  Straight Px={receipt.straight_bond_price:.4f} | Callable Px={receipt.callable_bond_price:.4f} | "
        f"Embedded Call={receipt.embedded_call_value:.4f} | MaxCalibErr={receipt.max_calibration_error:.2e}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def nss_curve_command(args: argparse.Namespace) -> None:
    """Run Nelson-Siegel-Svensson (1987/1994) Yield Curve Factor Fitting."""
    import json
    from dataclasses import asdict
    from src.analytics.nelson_siegel_svensson import (
        build_synthetic_nss_curve,
        fit_nelson_siegel_svensson,
        persist_nss_record,
    )

    ticker = str(getattr(args, "ticker", "UST")).strip().upper()
    mode = str(getattr(args, "mode", "normal"))

    maturities, yields = build_synthetic_nss_curve(mode=mode)
    receipt = fit_nelson_siegel_svensson(
        maturities=maturities,
        yields=yields,
        ticker=ticker,
    )
    persist_nss_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n📐 Nelson-Siegel-Svensson (1987/1994) Yield Curve [{receipt.ticker}]"
        f"\n  β₀(Level)={receipt.beta0_level*100:.3f}% | β₁(Slope)={receipt.beta1_slope*100:+.3f}% | "
        f"β₂(Curv1)={receipt.beta2_curvature*100:+.3f}% | β₃(Curv2)={receipt.beta3_second_hump*100:+.3f}%"
        f"\n  τ₁={receipt.tau1:.3f}y | τ₂={receipt.tau2:.3f}y | "
        f"10Y-2Y={receipt.spread_10y_2y_bps:+.2f} bps | RMSE={receipt.rmse_bps:.4f} bps | R²={receipt.r_squared:.6f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def gp_dynamic_command(args: argparse.Namespace) -> None:
    """Run Gârleanu & Pedersen (2013) Dynamic Trading Policy Optimization."""
    import json
    from dataclasses import asdict
    from src.analytics.garleanu_pedersen_trading import (
        build_synthetic_gp_inputs,
        persist_gp_record,
        solve_garleanu_pedersen,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    risk_aversion = float(getattr(args, "risk_aversion", 2.5))
    cost_bps = float(getattr(args, "cost_bps", 15.0))
    fast_rho = float(getattr(args, "fast_rho", 0.35))
    slow_rho = float(getattr(args, "slow_rho", 0.03))

    sigma, b_mat, phi, f_t, x_prev = build_synthetic_gp_inputs(
        n_assets=3,
        fast_rho=fast_rho,
        slow_rho=slow_rho,
    )
    receipt = solve_garleanu_pedersen(
        sigma=sigma,
        b_loadings=b_mat,
        phi_decay=phi,
        f_t=f_t,
        x_prev=x_prev,
        risk_aversion=risk_aversion,
        cost_bps=cost_bps,
        ticker=ticker,
    )
    persist_gp_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🎯 Gârleanu & Pedersen (2013) Dynamic Trading [{receipt.ticker}]"
        f"\n  γ={receipt.risk_aversion:.2f} | Cost={receipt.cost_bps:.1f} bps | "
        f"TradeRate={receipt.mean_trade_rate:.4f} | TurnoverReduction={receipt.turnover_reduction_pct:.1f}%"
        f"\n  AimRatio(Slow/Fast)={receipt.slow_alpha_weight_ratio:.3f} / {receipt.fast_alpha_weight_ratio:.3f} | "
        f"RiccatiRes={receipt.riccati_residual:.2e}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def dcc_garch_command(args: argparse.Namespace) -> None:
    """Run Engle (2002) Dynamic Conditional Correlation (DCC-GARCH(1,1)) Estimation."""
    import json
    from dataclasses import asdict
    from src.analytics.dcc_garch import (
        build_synthetic_dcc_returns,
        fit_dcc_garch,
        persist_dcc_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    n_obs = int(getattr(args, "n_obs", 220))
    regime = str(getattr(args, "regime", "crisis_spike"))

    rets = build_synthetic_dcc_returns(n_obs=n_obs, regime=regime)
    receipt = fit_dcc_garch(returns=rets, ticker=ticker)
    persist_dcc_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🔗 Engle (2002) DCC-GARCH(1,1) [{receipt.ticker}]"
        f"\n  N={receipt.n_obs} | Assets={receipt.n_assets} | "
        f"a={receipt.a_dcc:.4f}, b={receipt.b_dcc:.4f} (a+b={receipt.dcc_persistence:.4f})"
        f"\n  Latest ρ={receipt.latest_corr_mean:.4f} vs Uncond ρ̄={receipt.unconditional_corr_mean:.4f} "
        f"[{receipt.corr_min:.3f}, {receipt.corr_max:.3f}]"
        f"\n  LogLik(DCC)={receipt.dcc_loglik:.2f} vs CCC={receipt.ccc_loglik:.2f} (+{receipt.loglik_gain:.2f})"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def haircut_sharpe_command(args: argparse.Namespace) -> None:
    """Run Harvey & Liu (2015) Multiple-Testing Haircut Sharpe Ratio Analysis."""
    import json
    from dataclasses import asdict
    from src.analytics.harvey_liu_haircut_sharpe import (
        calculate_haircut_sharpe,
        persist_haircut_sharpe_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    sharpe = float(getattr(args, "sharpe", 1.85))
    n_obs = int(getattr(args, "n_obs", 1260))
    n_trials = int(getattr(args, "n_trials", 100))

    receipt = calculate_haircut_sharpe(
        sharpe_observed=sharpe,
        n_obs=n_obs,
        n_trials=n_trials,
        ticker=ticker,
    )
    persist_haircut_sharpe_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n✂️ Harvey & Liu (2015) Haircut Sharpe [{receipt.ticker}]"
        f"\n  N={receipt.n_obs} | M={receipt.n_trials} trials | "
        f"SR_obs={receipt.sharpe_observed:.3f} (t={receipt.t_stat_raw:.2f}, p_raw={receipt.p_value_raw:.4e})"
        f"\n  SR_BH={receipt.sharpe_bh:.3f} | SR_Holm={receipt.sharpe_holm:.3f} | "
        f"SR_Bonf={receipt.sharpe_bonferroni:.3f} | SR_BHY={receipt.sharpe_bhy:.3f} "
        f"(Haircut={receipt.haircut_pct_bhy:.1f}%)"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def lo_sharpe_command(args: argparse.Namespace) -> None:
    """Run Andrew Lo (2002) Autocorrelation-Adjusted Sharpe Ratio Analysis."""
    import json
    from dataclasses import asdict
    from src.analytics.lo_autocorr_sharpe import (
        build_synthetic_ar1_returns,
        calculate_lo_autocorr_sharpe,
        persist_lo_sharpe_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    q_horizon = int(getattr(args, "q", 12))
    rho1 = float(getattr(args, "rho1", 0.35))
    n_obs = int(getattr(args, "n_obs", 300))

    rets = build_synthetic_ar1_returns(n_obs=n_obs, rho1=rho1)
    receipt = calculate_lo_autocorr_sharpe(
        returns=rets,
        q_horizon=q_horizon,
        ticker=ticker,
    )
    persist_lo_sharpe_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n📉 Andrew Lo (2002) Autocorrelation-Adjusted Sharpe [{receipt.ticker}]"
        f"\n  N={receipt.n_obs} | q={receipt.q_horizon} | ρ₁={receipt.lag1_autocorr:+.4f} | "
        f"η(q)={receipt.eta_scaling_factor:.3f}"
        f"\n  SR_naive(q)={receipt.sharpe_naive_q:.3f} vs SR_Lo(q)={receipt.sharpe_lo_q:.3f} "
        f"(Inflation={receipt.inflation_pct:+.1f}%)"
        f"\n  95% HAC CI: [{receipt.ci95_low:.3f}, {receipt.ci95_high:.3f}] (SE={receipt.se_lo_q:.3f})"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def key_rate_immunization_command(args: argparse.Namespace) -> None:
    """Run Ho (1992) Key-Rate Duration & Fisher-Weil (1971) Liability Immunization."""
    import json
    from dataclasses import asdict
    from src.analytics.key_rate_immunization import (
        persist_krd_record,
        solve_key_rate_immunization,
    )

    ticker = str(getattr(args, "ticker", "ALM")).strip().upper()
    liab_mat = float(getattr(args, "liab_maturity", 10.0))
    mode = str(getattr(args, "mode", "ladder"))

    receipt = solve_key_rate_immunization(
        liability_maturity=liab_mat,
        mode=mode,
        ticker=ticker,
    )
    persist_krd_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🛡️ Ho (1992) Key-Rate Duration & Fisher-Weil Immunization [{receipt.ticker}]"
        f"\n  Liab T={receipt.liability_maturity:.1f}y | PV={receipt.liability_pv:.2f} | "
        f"Dur(A/L)={receipt.asset_duration:.3f}/{receipt.liability_duration:.3f} | "
        f"ConvSurplus={receipt.convexity_surplus:+.2f}"
        f"\n  KRD[1Y={receipt.krd_1y:.2f}, 2Y={receipt.krd_2y:.2f}, 5Y={receipt.krd_5y:.2f}, "
        f"10Y={receipt.krd_10y:.2f}, 30Y={receipt.krd_30y:.2f}] | TwistGap={receipt.krd_twist_l2_gap:.3f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def safety_first_command(args: argparse.Namespace) -> None:
    """Run Roy (1952), Kataoka (1963) & Telser (1955) Safety-First Portfolio Selection."""
    import json
    from dataclasses import asdict
    from src.analytics.roy_safety_first import (
        build_synthetic_safety_first_inputs,
        persist_safety_first_record,
        solve_safety_first_portfolio,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    threshold = float(getattr(args, "threshold", -0.10))
    alpha = float(getattr(args, "alpha", 0.05))

    mu, sigma = build_synthetic_safety_first_inputs(n_assets=4)
    receipt = solve_safety_first_portfolio(
        expected_returns=mu,
        cov_matrix=sigma,
        threshold_return=threshold,
        alpha_shortfall=alpha,
        ticker=ticker,
    )
    persist_safety_first_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🛡️ Roy (1952) / Kataoka / Telser Safety-First Portfolio [{receipt.ticker}]"
        f"\n  Threshold R_L={receipt.threshold_return*100:+.2f}% | α={receipt.alpha_shortfall:.3f} | "
        f"Roy SFR={receipt.roy_sfr:.3f} (P_shortfall={receipt.roy_shortfall_prob*100:.2f}%, Cheb={receipt.chebyshev_bound:.3f})"
        f"\n  Kataoka Floor={receipt.kataoka_floor*100:+.2f}% | "
        f"Telser Feasible={receipt.telser_feasible} (μ={receipt.telser_mean*100:+.2f}%, σ={receipt.telser_vol*100:.2f}%)"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def merton_crra_command(args: argparse.Namespace) -> None:
    """Run Samuelson (1969) & Merton (1969/1971) CRRA Lifetime Portfolio & Consumption."""
    import json
    from dataclasses import asdict
    from src.analytics.merton_crra_allocation import (
        calculate_merton_crra_allocation,
        persist_merton_crra_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    mu = float(getattr(args, "mu", 0.09))
    vol = float(getattr(args, "vol", 0.16))
    rf = float(getattr(args, "rf", 0.04))
    gamma = float(getattr(args, "gamma", 3.0))
    rho = float(getattr(args, "rho", 0.03))
    rho_state = float(getattr(args, "rho_state", -0.40))

    receipt = calculate_merton_crra_allocation(
        expected_return=mu,
        volatility=vol,
        risk_free_rate=rf,
        gamma_risk_aversion=gamma,
        time_discount_rate=rho,
        state_correlation=rho_state,
        ticker=ticker,
    )
    persist_merton_crra_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⏳ Samuelson (1969) & Merton (1969/1971) CRRA Portfolio [{receipt.ticker}]"
        f"\n  μ={receipt.expected_return*100:.2f}% | σ={receipt.volatility*100:.2f}% | rf={receipt.risk_free_rate*100:.2f}% | γ={receipt.gamma_risk_aversion:.2f}"
        f"\n  Myopic Share={receipt.merton_share_myopic*100:.2f}% | Hedging Demand={receipt.hedging_demand*100:+.2f}% | Total Weight={receipt.total_risky_weight*100:.2f}%"
        f"\n  Optimal c/W={receipt.consumption_wealth_ratio*100:.2f}% | Growth Rate={receipt.expected_growth_rate*100:+.2f}% | r_CE={receipt.certainty_equivalent_return*100:.2f}%"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def variance_swap_command(args: argparse.Namespace) -> None:
    """Run Carr & Madan (1999) Variance Swap Fair Strike Pricing & VRP Analysis."""
    import json
    from dataclasses import asdict
    from src.analytics.carr_madan_variance_swap import (
        calculate_carr_madan_variance_swap,
        persist_variance_swap_record,
    )

    ticker = str(getattr(args, "ticker", "SPY")).strip().upper()
    spot = float(getattr(args, "spot", 100.0))
    ttm = float(getattr(args, "ttm", 0.25))
    rf = float(getattr(args, "rf", 0.04))
    vol = float(getattr(args, "vol", 0.20))
    skew = float(getattr(args, "skew", -0.15))
    real_vol = float(getattr(args, "realized_vol", 0.17))
    n_strikes = int(getattr(args, "n_strikes", 200))

    receipt = calculate_carr_madan_variance_swap(
        spot_price=spot,
        time_to_maturity=ttm,
        risk_free_rate=rf,
        atm_implied_vol=vol,
        vol_skew_slope=skew,
        realized_vol=real_vol,
        n_strikes=n_strikes,
        ticker=ticker,
    )
    persist_variance_swap_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Carr & Madan (1999) Variance Swap Fair Strike [{receipt.ticker}]"
        f"\n  Spot={receipt.spot_price:.2f} | T={receipt.time_to_maturity:.2f}y | rf={receipt.risk_free_rate*100:.2f}%"
        f"\n  Fair Strike Vol σ_swap={receipt.fair_vol_strike*100:.2f}% | Fair K_var={receipt.fair_variance_strike:.6f}"
        f"\n  Realized Vol={receipt.realized_vol*100:.2f}% | VRP={receipt.vol_risk_premium*100:+.2f}% | Put/Call Ratio={receipt.put_call_variance_ratio:.3f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def kou_jump_command(args: argparse.Namespace) -> None:
    """Run Steven G. Kou (2002) Double Exponential Jump-Diffusion Option Pricing."""
    import json
    from dataclasses import asdict
    from src.analytics.kou_double_exponential_jump import (
        calculate_kou_option_price,
        persist_kou_record,
    )

    receipt = calculate_kou_option_price(
        spot_price=args.spot,
        strike_price=args.strike,
        time_to_maturity=args.ttm,
        risk_free_rate=args.rf,
        diffusion_vol=args.vol,
        jump_intensity=args.lambda_jump,
        prob_up_jump=args.p_up,
        eta1_up=args.eta1,
        eta2_down=args.eta2,
        ticker=args.ticker,
    )
    persist_kou_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Steven G. Kou (2002) Jump-Diffusion Option Pricing [{receipt.ticker}]"
        f"\n  Spot=${receipt.spot_price:.2f} | Strike=${receipt.strike_price:.2f} | T={receipt.time_to_maturity:.2f}y | rf={receipt.risk_free_rate*100:.2f}%"
        f"\n  Kou Call=${receipt.kou_call_price:.4f} | Kou Put=${receipt.kou_put_price:.4f} | BS Call=${receipt.bs_benchmark_call:.4f}"
        f"\n  Jump Premium=${receipt.jump_premium:+.4f} | ATM Skew={receipt.atm_skew*100:+.2f}%"
        f"\n  Jump λ={receipt.jump_intensity:.2f} | p_up={receipt.prob_up_jump*100:.1f}% | η_up={receipt.eta1_up:.1f} | η_down={receipt.eta2_down:.1f}"
        f"\n  Compensated Drift ζ={receipt.compensated_drift:+.4f} | Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def sabr_vol_command(args: argparse.Namespace) -> None:
    """Run Patrick S. Hagan et al. (2002) SABR Stochastic Volatility Smile Evaluation."""
    import json
    from dataclasses import asdict
    from src.analytics.sabr_stochastic_volatility import (
        calculate_sabr_profile,
        persist_sabr_record,
    )

    receipt = calculate_sabr_profile(
        forward_price=args.forward,
        time_to_maturity=args.ttm,
        alpha=args.alpha,
        beta=args.beta,
        rho=args.rho,
        nu=args.nu,
        ticker=args.ticker,
    )
    persist_sabr_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Patrick S. Hagan et al. (2002) SABR Volatility Smile [{receipt.ticker}]"
        f"\n  Forward F={receipt.forward_price:.2f} | T={receipt.time_to_maturity:.2f}y | α={receipt.alpha:.4f} | β={receipt.beta:.2f} | ρ={receipt.rho:+.2f} | ν={receipt.nu:.2f}"
        f"\n  ATM Vol σ_ATM={receipt.atm_vol*100:.2f}% | 10% OTM Put Vol={receipt.otm_put_vol*100:.2f}% | 10% OTM Call Vol={receipt.otm_call_vol*100:.2f}%"
        f"\n  Skew Slope={receipt.skew_slope*100:+.2f}% | Smile Convexity={receipt.smile_convexity*100:+.2f}%"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )
