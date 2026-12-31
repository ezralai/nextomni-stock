"""Fund delegation, debt maturity, bubbles, and fixed-income CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def berk_green_command(args: argparse.Namespace) -> None:
    """CLI handler for Berk & Green (2004) Rational Fund Flows & Alpha Capacity Engine."""
    import json
    from src.analytics.berk_green_fund_flows import (
        calculate_berk_green_equilibrium,
        persist_berk_green_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    prior = float(getattr(args, "prior", 0.03) if getattr(args, "prior", None) is not None else 0.03)
    realized = float(getattr(args, "realized", 0.06) if getattr(args, "realized", None) is not None else 0.06)
    fee = float(getattr(args, "fee", 0.010) if getattr(args, "fee", None) is not None else 0.010)
    cost_a = float(getattr(args, "cost_a", 0.005) if getattr(args, "cost_a", None) is not None else 0.005)
    aum = float(getattr(args, "aum", 3.0) if getattr(args, "aum", None) is not None else 3.0)

    try:
        receipt = calculate_berk_green_equilibrium(
            prior_skill_phi0=prior,
            realized_alpha_r=realized,
            management_fee_f=fee,
            cost_convexity_a=cost_a,
            current_aum_q=aum,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_berk_green_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Berk & Green evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Berk & Green (2004) Rational Fund Flows & Alpha Capacity Engine")
    print("=" * 80)
    print(f"  Fund / Strategy Ticker:         {receipt.ticker} (Current AUM: ${receipt.current_aum_q:.2f}B | Fee: {receipt.management_fee_f * 100:.2f}%)")
    print(f"  Prior Skill / Realized Alpha:   {receipt.prior_skill_phi0 * 100:.2f}% | {receipt.realized_alpha_r * 100:.2f}% (Signal Weight={receipt.signal_weight:.3f})")
    print(f"  Bayesian Posterior Skill phi:   {receipt.posterior_skill_phi_hat * 100:.2f}% (Scale Cost a={receipt.cost_convexity_a:.4f})")
    print("-" * 80)
    print("  Decreasing-Returns Equilibrium & Fee Rent Capture:")
    print(f"    Equilibrium AUM q*:           ${receipt.equilibrium_aum_q_star:.2f}B (Utilization: {receipt.capacity_utilization_pct:.1f}%)")
    print(f"    Predicted Rational Flow d_q:  {receipt.expected_flow_delta_q:+.2f}B ({receipt.flow_pct_of_aum:+.1f}%)")
    print(f"    Current vs Eq Net Alpha:      {receipt.current_net_alpha * 100:+.2f}% vs {receipt.equilibrium_net_alpha * 100:.2f}%")
    print(f"    Equilibrium Fee Rent (f*q*):  {receipt.equilibrium_fee_revenue * 1000:.2f}M (Opt Fee f*={receipt.optimal_monopoly_fee_f_star * 100:.2f}%, Max Rent={receipt.max_manager_fee_rent * 1000:.2f}M)")
    print("-" * 80)
    print(f"  Capacity & Flow Regime:         {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def diamond_maturity_command(args: argparse.Namespace) -> None:
    """CLI handler for Douglas W. Diamond (1991) Debt Maturity Structure & Liquidity Risk Engine."""
    import json
    from src.analytics.diamond_debt_maturity import (
        calculate_diamond_debt_maturity,
        persist_diamond_maturity_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    f_prob = float(getattr(args, "rating_f", 0.72) if getattr(args, "rating_f", None) is not None else 0.72)
    liq_l = float(getattr(args, "liq_l", 0.70) if getattr(args, "liq_l", None) is not None else 0.70)
    rent_c = float(getattr(args, "rent_c", 0.50) if getattr(args, "rent_c", None) is not None else 0.50)
    qg = float(getattr(args, "qg", 0.25) if getattr(args, "qg", None) is not None else 0.25)
    qb = float(getattr(args, "qb", 0.80) if getattr(args, "qb", None) is not None else 0.80)

    try:
        receipt = calculate_diamond_debt_maturity(
            prior_good_prob_f=f_prob,
            liquidation_value_l=liq_l,
            control_rent_c=rent_c,
            good_bad_news_prob_qg=qg,
            bad_bad_news_prob_qb=qb,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_diamond_maturity_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Diamond debt maturity evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Douglas W. Diamond (1991) Debt Maturity Structure & Rollover Liquidity Risk Engine")
    print("=" * 80)
    print(f"  Borrower / Ticker:              {receipt.ticker} (Prior Rating f={receipt.prior_good_prob_f:.2f}, Downgrade f_d={receipt.downgrade_posterior_fd:.2f})")
    print(f"  Payoff X / Liq L / Control C:   {receipt.continuation_payoff_x:.2f} | {receipt.liquidation_value_l:.2f} | {receipt.control_rent_c:.2f} (q_G={receipt.good_bad_news_prob_qg:.2f}, q_B={receipt.bad_bad_news_prob_qb:.2f})")
    print(f"  Feasibility (ST / LT) & Panic:  {receipt.short_term_feasible} / {receipt.long_term_feasible} | Rollover Panic: {receipt.rollover_panic_triggered}")
    print("-" * 80)
    print("  Maturity Tradeoff (Screening Capture vs. Rollover Liquidation):")
    print(f"    Recommended Maturity:         {receipt.recommended_maturity} (Net ST-LT Advantage: {receipt.short_vs_long_net_advantage:+.4f})")
    print(f"    Short vs Long Payoffs U_ST/LT:{receipt.short_term_utility_ust:.4f} | {receipt.long_term_utility_ult:.4f}")
    print(f"    Upgrade Gain / Rollover Cost: +{receipt.upgrade_screening_gain:.4f} | -{receipt.rollover_liquidation_cost:.4f}")
    print(f"    Contract Faces (R_ST / R_LT): {receipt.short_term_face_rst:.4f} | {receipt.long_term_face_rlt:.4f}")
    print("-" * 80)
    print(f"  Debt Maturity Regime:           {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def blanchard_watson_command(args: argparse.Namespace) -> None:
    """CLI handler for Blanchard & Watson (1982) Rational Speculative Bubbles Engine."""
    import json
    from src.analytics.blanchard_watson_bubble import (
        calculate_blanchard_watson_bubble,
        persist_blanchard_watson_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    price = float(getattr(args, "price", 150.0) if getattr(args, "price", None) is not None else 150.0)
    fund = float(getattr(args, "fundamental", 100.0) if getattr(args, "fundamental", None) is not None else 100.0)
    rate_r = float(getattr(args, "rate", 0.05) if getattr(args, "rate", None) is not None else 0.05)
    pi_surv = float(getattr(args, "pi", 0.85) if getattr(args, "pi", None) is not None else 0.85)

    try:
        receipt = calculate_blanchard_watson_bubble(
            observed_price_p=price,
            fundamental_value_f=fund,
            discount_rate_r=rate_r,
            survival_prob_pi=pi_surv,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_blanchard_watson_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Blanchard & Watson evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Blanchard & Watson (1982) Rational Speculative Bubbles Engine")
    print("=" * 80)
    print(f"  Asset / Ticker:                 {receipt.ticker} (Discount r={receipt.discount_rate_r * 100:.2f}%)")
    print(f"  Price P_t / Fundamental F_t:    ${receipt.observed_price_p:.2f} | ${receipt.fundamental_value_f:.2f}")
    print(f"  Speculative Bubble B_t (Share): ${receipt.bubble_component_b:.2f} ({receipt.bubble_share_pct:.1f}% of Price)")
    print("-" * 80)
    print("  Euler Martingale Dynamics & Crash Hazard:")
    print(f"    Survival pi / Crash Hazard:   {receipt.survival_prob_pi * 100:.1f}% | {receipt.crash_prob * 100:.1f}% (Exp Horizon: {receipt.expected_remaining_periods:.1f} periods)")
    print(f"    Required Bubble Growth (1+r)/pi-1: {receipt.required_bubble_growth * 100:.2f}% (Surviving Asset Ret: {receipt.surviving_asset_return * 100:.2f}%)")
    print(f"    Euler Exp E[B_t+1] / Surv:    ${receipt.expected_next_bubble:.2f} | ${receipt.next_surviving_bubble:.2f}")
    print(f"    Instantaneous Burst Loss:     -{receipt.burst_drawdown_loss_pct:.1f}%")
    print("-" * 80)
    print(f"  Speculative Bubble Regime:      {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def black_zero_beta_command(args: argparse.Namespace) -> None:
    """CLI handler for Fischer Black (1972) Zero-Beta CAPM & SML Flattening Engine."""
    import json
    from src.analytics.black_zero_beta_capm import (
        calculate_black_zero_beta_capm,
        persist_black_zero_beta_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta = float(getattr(args, "beta", 0.70) if getattr(args, "beta", None) is not None else 0.70)
    rf = float(getattr(args, "rf", 0.035) if getattr(args, "rf", None) is not None else 0.035)
    rz = float(getattr(args, "rz", 0.055) if getattr(args, "rz", None) is not None else 0.055)
    rm = float(getattr(args, "rm", 0.095) if getattr(args, "rm", None) is not None else 0.095)

    try:
        receipt = calculate_black_zero_beta_capm(
            asset_beta=beta,
            risk_free_rate_rf=rf,
            zero_beta_rate_rz=rz,
            market_return_rm=rm,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_black_zero_beta_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Black Zero-Beta CAPM evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Fischer Black (1972) Zero-Beta CAPM & SML Flattening Engine")
    print("=" * 80)
    print(f"  Asset / Ticker:                 {receipt.ticker} (Beta: {receipt.asset_beta:.2f})")
    print(f"  Rates (rf / R_z / R_m):         {receipt.risk_free_rate_rf * 100:.2f}% | {receipt.zero_beta_rate_rz * 100:.2f}% | {receipt.market_return_rm * 100:.2f}% (ZB Spread: +{receipt.zero_beta_spread * 100:.2f}%)")
    print("-" * 80)
    print("  Security Market Line Flattening & CAPM Comparison:")
    print(f"    Black Expected Return:        {receipt.black_expected_return * 100:.2f}% / yr (Slope: {receipt.black_sml_slope * 100:.2f}%)")
    print(f"    Sharpe-Lintner Expected Ret:  {receipt.sharpe_lintner_return * 100:.2f}% / yr (Slope: {receipt.sharpe_lintner_slope * 100:.2f}%)")
    print(f"    SML Alpha Wedge (Black - SL): {receipt.sml_alpha_wedge_pct:+.2f}% | SML Flattening: {receipt.sml_flattening_pct:.1f}%")
    print("-" * 80)
    print(f"  Zero-Beta Pricing Regime:       {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def stein_internal_capital_command(args: argparse.Namespace) -> None:
    """CLI handler for Jeremy C. Stein (1997) Internal Capital Markets & Winner-Picking Engine."""
    import json
    from src.analytics.stein_internal_capital import (
        calculate_stein_internal_capital,
        persist_stein_internal_capital_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    th1 = float(getattr(args, "theta1", 8.0) if getattr(args, "theta1", None) is not None else 8.0)
    th2 = float(getattr(args, "theta2", 4.0) if getattr(args, "theta2", None) is not None else 4.0)
    c1 = float(getattr(args, "c1", 5.0) if getattr(args, "c1", None) is not None else 5.0)
    c2 = float(getattr(args, "c2", 5.0) if getattr(args, "c2", None) is not None else 5.0)
    lam = float(getattr(args, "agency_lambda", 0.20) if getattr(args, "agency_lambda", None) is not None else 0.20)

    try:
        receipt = calculate_stein_internal_capital(
            div1_productivity_theta1=th1,
            div2_productivity_theta2=th2,
            div1_standalone_budget_c1=c1,
            div2_standalone_budget_c2=c2,
            agency_subsidy_lambda=lam,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_stein_internal_capital_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Stein internal capital evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Stein (1997) Internal Capital Markets & Winner-Picking Engine")
    print("=" * 80)
    print(f"  Conglomerate / Ticker:          {receipt.ticker} (Budget Constrained: {receipt.budget_constrained})")
    print(f"  Productivities (th1 / th2):     {receipt.div1_productivity_theta1:.2f} | {receipt.div2_productivity_theta2:.2f} (Standalone C: ${receipt.div1_standalone_budget_c1:.2f} + ${receipt.div2_standalone_budget_c2:.2f})")
    print(f"  Socialism Friction lambda:      {receipt.agency_subsidy_lambda * 100:.1f}% (Total Capital: ${receipt.total_available_capital:.2f} vs FB ${receipt.first_best_capacity_sum:.2f})")
    print("-" * 80)
    print("  Internal Capital Allocation & Conglomerate Value:")
    print(f"    Winner-Pick (K1* / K2*):      ${receipt.winner_pick_k1:.2f} | ${receipt.winner_pick_k2:.2f} (Equal MP={receipt.marginal_product_div1:.3f})")
    print(f"    Actual HQ Alloc (K1 / K2):    ${receipt.actual_alloc_k1:.2f} | ${receipt.actual_alloc_k2:.2f}")
    print(f"    Standalone vs Conglom Value:  ${receipt.standalone_total_value:.2f} -> ${receipt.actual_conglomerate_value:.2f}")
    print(f"    Conglomerate Premium (Net):   ${receipt.net_conglomerate_premium:+.2f} ({receipt.conglomerate_premium_pct:+.2f}%)")
    print(f"    Winner Surplus / Agency Loss: +${receipt.gross_winner_picking_surplus:.2f} | -${receipt.agency_socialism_loss:.2f}")
    print("-" * 80)
    print(f"  Internal Capital Regime:        {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def stambaugh_bias_command(args: argparse.Namespace) -> None:
    """CLI handler for Stambaugh (1999) Predictive Regressions & Finite-Sample Bias Engine."""
    import json
    from src.analytics.stambaugh_predictive_bias import (
        calculate_stambaugh_bias,
        persist_stambaugh_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    ols_b = float(getattr(args, "ols_beta", 0.08) if getattr(args, "ols_beta", None) is not None else 0.08)
    rho = float(getattr(args, "rho", 0.96) if getattr(args, "rho", None) is not None else 0.96)
    gamma = float(getattr(args, "gamma", -0.80) if getattr(args, "gamma", None) is not None else -0.80)
    sample_t = int(getattr(args, "sample_t", 40) if getattr(args, "sample_t", None) is not None else 40)
    se_b = float(getattr(args, "std_err", 0.035) if getattr(args, "std_err", None) is not None else 0.035)

    try:
        receipt = calculate_stambaugh_bias(
            ols_beta=ols_b,
            ar1_rho=rho,
            gamma_cov_ratio=gamma,
            sample_size_t=sample_t,
            ols_std_err=se_b,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_stambaugh_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Stambaugh predictive bias evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Stambaugh (1999) Predictive Regressions & Finite-Sample Bias Engine")
    print("=" * 80)
    print(f"  Asset / Signal Ticker:          {receipt.ticker} (Sample Horizon T: {receipt.sample_size_t})")
    print(f"  Predictor Persistence rho (Adj):{receipt.ar1_rho:.4f} (Kendall Adj: {receipt.kendall_adjusted_rho:.4f})")
    print(f"  Shock Cov Ratio gamma = Cuv/Vv: {receipt.gamma_cov_ratio:+.4f} (OLS SE: {receipt.ols_std_err:.4f})")
    print("-" * 80)
    print("  Finite-Sample Predictive Bias Decomposition:")
    print(f"    Raw OLS Predictive Slope:     {receipt.ols_beta:+.6f} (OLS t-stat: {receipt.ols_t_stat:+.2f})")
    print(f"    Stambaugh Finite-Sample Bias: {receipt.stambaugh_bias:+.6f} ({receipt.bias_share_pct:.1f}% of OLS slope)")
    print(f"    Stambaugh Bias-Adjusted Slope:{receipt.bias_adjusted_beta:+.6f} (Adj t-stat: {receipt.adjusted_t_stat:+.2f})")
    print(f"    True Signal Retention Ratio:  {receipt.signal_retention_ratio * 100:.1f}%")
    print("-" * 80)
    print(f"  Predictability Durability:      {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def amihud_mendelson_command(args: argparse.Namespace) -> None:
    """CLI handler for Amihud & Mendelson (1986) Bid-Ask Spread & Clientele Engine."""
    import json
    from src.analytics.amihud_mendelson_clientele import (
        calculate_amihud_mendelson_clientele,
        persist_amihud_mendelson_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    spread = float(getattr(args, "spread", 0.015) if getattr(args, "spread", None) is not None else 0.015)
    base_r0 = float(getattr(args, "base_r0", 0.06) if getattr(args, "base_r0", None) is not None else 0.06)
    turnover = float(getattr(args, "turnover", 1.0) if getattr(args, "turnover", None) is not None else 1.0)

    try:
        receipt = calculate_amihud_mendelson_clientele(
            proportional_spread_s=spread,
            base_liquid_return_r0=base_r0,
            investor_turnover_mu=turnover,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_amihud_mendelson_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Amihud & Mendelson evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Amihud & Mendelson (1986) Bid-Ask Spread & Clientele Engine")
    print("=" * 80)
    print(f"  Asset / Ticker:                 {receipt.ticker} (Spread: {receipt.spread_bps:.1f} bps = {receipt.proportional_spread_s * 100:.2f}%)")
    print(f"  Base Return R_0 / Turnover mu:  {receipt.base_liquid_return_r0 * 100:.2f}% | {receipt.investor_turnover_mu:.2f}/yr ({receipt.investor_holding_years:.2f}y hold)")
    print(f"  Equilibrium Clientele Cohort:   {receipt.equilibrium_clientele_tier} (Opt Hold: {receipt.optimal_clientele_holding_years:.2f}y)")
    print("-" * 80)
    print("  Concave Spread-Return Pricing & Clientele Net Yield:")
    print(f"    Gross Expected Return R(S):   {receipt.gross_expected_return * 100:.2f}% / yr")
    print(f"    Illiquidity Return Premium:   +{receipt.illiquidity_premium_bps:.2f} bps")
    print(f"    Investor Spread-Net Return:   {receipt.investor_net_return * 100:.2f}% (Alpha vs R0: {receipt.clientele_net_alpha_bps:+.1f} bps)")
    print(f"    Spread-Compression Uplift:    +{receipt.spread_compression_upside_pct:.2f}% Valuation Re-rating")
    print("-" * 80)
    print(f"  Clientele Alignment Regime:     {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def black76_command(args: argparse.Namespace) -> None:
    """CLI handler for Fischer Black (1976) Futures & Commodity Option Pricing Engine."""
    import json
    from src.analytics.black76_futures_options import (
        calculate_black76_option,
        persist_black76_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    fut_f = float(getattr(args, "futures", 100.0) if getattr(args, "futures", None) is not None else 100.0)
    strike = float(getattr(args, "strike", 100.0) if getattr(args, "strike", None) is not None else 100.0)
    maturity = float(getattr(args, "maturity", 1.0) if getattr(args, "maturity", None) is not None else 1.0)
    rate_r = float(getattr(args, "rate", 0.05) if getattr(args, "rate", None) is not None else 0.05)
    vol = float(getattr(args, "vol", 0.25) if getattr(args, "vol", None) is not None else 0.25)
    opt_type = str(getattr(args, "type", "CALL") or "CALL").strip().upper()

    try:
        receipt = calculate_black76_option(
            futures_price_f=fut_f,
            strike_k=strike,
            maturity_years=maturity,
            risk_free_rate_r=rate_r,
            volatility=vol,
            option_type=opt_type,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_black76_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Black-76 futures option evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Fischer Black (1976) Futures & Commodity Option Pricing Engine")
    print("=" * 80)
    print(f"  Contract / Ticker:              {receipt.ticker} (Futures {receipt.option_type})")
    print(f"  Futures F / Strike K / Expiry:  ${receipt.futures_price_f:.2f} | ${receipt.strike_k:.2f} | {receipt.maturity_years:.2f}y")
    print(f"  Vol sigma / Rate r / Discount:  {receipt.volatility * 100:.2f}% | {receipt.risk_free_rate_r * 100:.2f}% | df={receipt.discount_factor:.4f}")
    print("-" * 80)
    print("  Black-76 Forward Option Valuation & Futures Greeks:")
    print(f"    Option Value ({receipt.option_type}):        ${receipt.option_price:.4f} (Intrinsic: ${receipt.discounted_intrinsic:.4f}, Time: ${receipt.time_value_premium:.4f})")
    print(f"    Call / Put Parity Pair:       ${receipt.call_price:.4f} | ${receipt.put_price:.4f}")
    print(f"    Futures Delta / Gamma:        {receipt.futures_delta:+.4f} | {receipt.futures_gamma:.5f}")
    print(f"    Vega / Theta / Disc Rho:      {receipt.vega:.4f} | {receipt.theta_annual:+.4f}/yr | {receipt.discount_rho:+.4f}")
    print("-" * 80)
    print(f"  Forward Option Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def merton_perold_command(args: argparse.Namespace) -> None:
    """CLI handler for Merton & Perold (1993) Risk Capital & Allocation Engine."""
    import json
    from src.analytics.merton_perold_risk_capital import (
        calculate_merton_perold_risk_capital,
        persist_merton_perold_record,
    )

    receipt = calculate_merton_perold_risk_capital(
        unit1_asset_v1=args.v1,
        unit1_volatility=args.vol1,
        unit2_asset_v2=args.v2,
        unit2_volatility=args.vol2,
        cross_unit_correlation=args.corr,
        horizon_years=args.horizon,
        risk_free_rate_r=args.rate,
        expected_excess_return=args.excess_return,
        ticker=args.ticker,
    )
    persist_merton_perold_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"MERTON & PEROLD (1993) RISK CAPITAL AUDIT RECEIPT — {receipt.ticker}")
    print("=" * 80)
    print(f"  Unit 1 Exposure / Vol:          ${receipt.unit1_asset_v1:.2f} / {receipt.unit1_volatility * 100:.2f}%")
    print(f"  Unit 2 Exposure / Vol:          ${receipt.unit2_asset_v2:.2f} / {receipt.unit2_volatility * 100:.2f}%")
    print(f"  Correlation (rho) / Horizon:    {receipt.cross_unit_correlation:+.2f} / {receipt.horizon_years:.2f}y")
    print(f"  Standalone RC_1 / RC_2:         ${receipt.standalone_rc_1:.4f} / ${receipt.standalone_rc_2:.4f}")
    print(f"  Firm Portfolio RC_P:            ${receipt.portfolio_rc:.4f} (Vol: {receipt.portfolio_volatility * 100:.2f}%)")
    print(f"  Marginal RC_1 / Unalloc Gap:    ${receipt.marginal_rc_1:.4f} / ${receipt.unallocated_capital_gap:.4f}")
    print(f"  Euler RC_1 / RC_2 (100%):       ${receipt.euler_rc_1:.4f} / ${receipt.euler_rc_2:.4f}")
    print(f"  Diversification Benefit:        ${receipt.diversification_benefit:.4f} ({receipt.diversification_benefit_pct * 100:.2f}%)")
    print(f"  Standalone / Euler RAROC:       {receipt.standalone_raroc * 100:.2f}% / {receipt.euler_raroc * 100:.2f}%")
    print(f"  Institutional Regime:           {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def fama_bliss_command(args: argparse.Namespace) -> None:
    """CLI handler for Fama & Bliss (1987) Forward-Spot Spread & Bond Excess Return Engine."""
    import json
    from src.analytics.fama_bliss_forward_spread import (
        calculate_fama_bliss_forward_spread,
        persist_fama_bliss_record,
    )

    receipt = calculate_fama_bliss_forward_spread(
        spot_y1=args.y1,
        long_yn=args.yn,
        maturity_n=args.maturity,
        prev_maturity_y_nm1=args.y_nm1,
        next_y_nm1=args.next_y1,
        ticker=args.ticker,
    )
    persist_fama_bliss_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print(f"FAMA & BLISS (1987) FORWARD-SPOT AUDIT RECEIPT — {receipt.ticker} ({receipt.maturity_n}y)")
    print("=" * 80)
    print(f"  1y Spot Rate / n-Year Spot:     {receipt.spot_y1 * 100:.2f}% / {receipt.long_yn * 100:.2f}%")
    print(f"  Implied Forward Rate f(n):      {receipt.implied_forward_fn * 100:.2f}%")
    print(f"  Forward-Spot Spread s(n):       {receipt.forward_spot_spread * 100:+.2f}% ({receipt.forward_spread_bps:+.1f} bps)")
    print(f"  1y Holding / Excess Return rx:  {receipt.holding_return_hn * 100:+.2f}% / {receipt.excess_bond_return_rx * 100:+.2f}%")
    print(f"  Scaled Future Yield Shift:      {receipt.scaled_yield_change * 100:+.2f}% (Res: {receipt.identity_residual:.2e})")
    print(f"  EH Breakeven Yield Shift:       {receipt.eh_breakeven_yield_shift * 100:+.2f}%/yr")
    print(f"  Term Premium Regime:            {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
