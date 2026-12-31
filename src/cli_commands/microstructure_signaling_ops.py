"""Microstructure signaling, term structure, and option/credit boundary CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def glosten_milgrom_command(args: argparse.Namespace) -> None:
    """CLI handler for Glosten & Milgrom (1985) Sequential Trade Adverse Selection Spread Engine."""
    import json
    from src.analytics.glosten_milgrom_spread import (
        calculate_glosten_milgrom_spread,
        evaluate_glosten_milgrom_profile,
        persist_glosten_milgrom_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    v_low = getattr(args, "value_low", None)
    v_high = getattr(args, "value_high", None)
    pi = float(getattr(args, "pi", 0.25) if getattr(args, "pi", None) is not None else 0.25)
    prior = float(getattr(args, "prior", 0.50) if getattr(args, "prior", None) is not None else 0.50)

    try:
        if v_low is not None and v_high is not None:
            receipt = calculate_glosten_milgrom_spread(
                value_low=float(v_low),
                value_high=float(v_high),
                informed_fraction_pi=pi,
                prior_prob_high=prior,
                order_flow=[1, 1, -1],
                ticker=ticker,
            )
        else:
            receipt = evaluate_glosten_milgrom_profile(
                prices=[],
                ticker=ticker,
                informed_fraction_pi=pi,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_glosten_milgrom_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Glosten-Milgrom evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Glosten & Milgrom (1985) Adverse Selection Spread Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  True States (V_L / V_H):        ${receipt.value_low:.2f} / ${receipt.value_high:.2f} (Band: ${receipt.value_uncertainty_band:.2f})")
    print(f"  Informed Flow Fraction (pi):    {receipt.informed_fraction_pi * 100:.1f}% | Prior High Prob: {receipt.prior_prob_high * 100:.1f}%")
    print("-" * 80)
    print("  Specialist Quote Setting & Bayesian Discovery:")
    print(f"    Initial Bid / Ask Quote:      ${receipt.initial_bid:.2f} / ${receipt.initial_ask:.2f} (Mid: ${receipt.initial_midprice:.2f})")
    print(f"    Initial Adverse Spread:       ${receipt.initial_spread:.2f} ({receipt.initial_spread_bps:.1f} bps)")
    print(f"    Posterior High Prob ({receipt.order_flow_steps} trades):{receipt.posterior_prob_high * 100:.1f}%")
    print(f"    Final Bid / Ask Quote:        ${receipt.final_bid:.2f} / ${receipt.final_ask:.2f} (Spread: ${receipt.final_spread:.2f})")
    print(f"    Spread Narrowing / Discovery: {receipt.spread_narrowing_pct * 100:.1f}% | Std Reduction: ${receipt.price_discovery_gain:.2f}")
    print("-" * 80)
    print(f"  Microstructure Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def leland_pyle_command(args: argparse.Namespace) -> None:
    """CLI handler for Leland & Pyle (1977) Insider Ownership Signaling Engine."""
    import json
    from src.analytics.leland_pyle_signaling import (
        calculate_leland_pyle_equilibrium,
        evaluate_leland_pyle_profile,
        persist_leland_pyle_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    floor_val = getattr(args, "floor_value", None)
    alpha = float(getattr(args, "alpha", 0.55) if getattr(args, "alpha", None) is not None else 0.55)
    vol = float(getattr(args, "volatility", 0.40) if getattr(args, "volatility", None) is not None else 0.40)
    gamma = float(getattr(args, "gamma", 3.0) if getattr(args, "gamma", None) is not None else 3.0)
    true_val = getattr(args, "true_value", None)

    try:
        if floor_val is not None:
            fv = float(floor_val)
            tv = float(true_val) if true_val is not None else fv * 1.15
            receipt = calculate_leland_pyle_equilibrium(
                floor_value_mu_min=fv,
                true_project_value=tv,
                annual_volatility=vol,
                relative_risk_aversion=gamma,
                insider_retention_alpha=alpha,
                ticker=ticker,
            )
        else:
            receipt = evaluate_leland_pyle_profile(
                prices=[],
                ticker=ticker,
                insider_retention_alpha=alpha,
                relative_risk_aversion=gamma,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_leland_pyle_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Leland-Pyle signaling evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Leland & Pyle (1977) Insider Ownership Signaling Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Lemon Floor (mu_min) / True Val:${receipt.floor_value_mu_min:.2f} / ${receipt.true_project_value:.2f}")
    print(f"  Insider Equity Stake (alpha):   {receipt.insider_retention_alpha * 100:.1f}% (Volatility: {receipt.annual_volatility * 100:.1f}%)")
    print("-" * 80)
    print("  Separating Signaling Equilibrium:")
    print(f"    Signaled Market Valuation:    ${receipt.signaled_market_value:.2f} (+${receipt.signaling_premium_dollar:.2f}, +{receipt.signaling_premium_pct * 100:.1f}%)")
    print(f"    Marginal Sensitivity dV/da:   ${receipt.marginal_value_sensitivity:.2f} (Scale K: ${receipt.signaling_scale_k:.2f})")
    print(f"    Diversification Risk Cost:    ${receipt.diversification_risk_cost:.2f} (Intermediary Threshold)")
    print(f"    Quality-Implied Alpha*:       {receipt.quality_implied_alpha * 100:.1f}% (Mispricing: ${receipt.market_mispricing_wedge:+.2f})")
    print("-" * 80)
    print(f"  Leland-Pyle Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def ross_signaling_command(args: argparse.Namespace) -> None:
    """CLI handler for Stephen A. Ross (1977) Incentive Debt-Signaling Engine."""
    import json
    from src.analytics.ross_debt_signaling import (
        calculate_ross_debt_signaling,
        evaluate_ross_signaling_profile,
        persist_ross_signaling_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    floor_t = getattr(args, "floor_t", None)
    true_t = getattr(args, "true_t", None)
    debt = getattr(args, "debt", None)
    penalty = float(getattr(args, "penalty", 60.0) if getattr(args, "penalty", None) is not None else 60.0)

    try:
        if floor_t is not None or debt is not None:
            t0 = float(floor_t) if floor_t is not None else 100.0
            tt = float(true_t) if true_t is not None else t0 * 1.60
            f_val = float(debt) if debt is not None else 65.0
            receipt = calculate_ross_debt_signaling(
                floor_quality_t_min=t0,
                true_quality_t=tt,
                debt_face_value=f_val,
                bankruptcy_penalty_l=penalty,
                ticker=ticker,
            )
        else:
            receipt = evaluate_ross_signaling_profile(
                prices=[],
                ticker=ticker,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_ross_signaling_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Ross debt-signaling evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Ross (1977) Incentive Debt-Signaling Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Quality Ceilings (t_min/t_true):{receipt.floor_quality_t_min:.2f} / {receipt.true_quality_t:.2f}")
    print(f"  Debt Signal (F) / Penalty (L):  ${receipt.debt_face_value:.2f} | ${receipt.bankruptcy_penalty_l:.2f} (kappa: {receipt.kappa_incentive_coeff:.2f})")
    print("-" * 80)
    print("  Separating Debt-Signaling Equilibrium:")
    print(f"    Signaled Market Valuation:    ${receipt.signaled_market_value:.2f} (+{receipt.signaling_valuation_lift_pct * 100:.1f}% above floor ${receipt.floor_market_value:.2f})")
    print(f"    Optimal Separating Debt F*:   ${receipt.optimal_separating_debt_f_star:.2f} (dV_0/dF: {receipt.marginal_value_dv_df:.4f})")
    print(f"    Default Prob (True/Signaled): {receipt.true_default_probability * 100:.1f}% / {receipt.signaled_default_probability * 100:.1f}%")
    print(f"    Mimicry Deterrence Gap:       ${receipt.mimicry_deterrence_gap:.2f}")
    print("-" * 80)
    print(f"  Ross Signaling Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def diamond_monitoring_command(args: argparse.Namespace) -> None:
    """CLI handler for Douglas W. Diamond (1984) Financial Intermediation & Delegated Monitoring Engine."""
    import json
    from src.analytics.diamond_delegated_monitoring import (
        calculate_diamond_delegated_monitoring,
        evaluate_diamond_monitoring_profile,
        persist_diamond_monitoring_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    borrowers = getattr(args, "borrowers", None)
    corr = float(getattr(args, "correlation", 0.05) if getattr(args, "correlation", None) is not None else 0.05)
    depositors = int(getattr(args, "depositors", 10) if getattr(args, "depositors", None) is not None else 10)
    k_cost = float(getattr(args, "monitoring_cost", 2.0) if getattr(args, "monitoring_cost", None) is not None else 2.0)

    try:
        if borrowers is not None:
            receipt = calculate_diamond_delegated_monitoring(
                num_borrowers_n=int(borrowers),
                depositors_per_firm_m=depositors,
                monitoring_cost_k=k_cost,
                loan_correlation_rho=corr,
                ticker=ticker,
            )
        else:
            receipt = evaluate_diamond_monitoring_profile(
                prices=[],
                ticker=ticker,
                loan_correlation_rho=corr,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_diamond_monitoring_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Diamond delegated monitoring evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Diamond (1984) Financial Intermediation & Delegated Monitoring Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Pooled Borrowers (N) / Lenders: {receipt.num_borrowers_n} firms | {receipt.depositors_per_firm_m} depositors/firm")
    print(f"  Monitoring Cost (K) / Loan Corr:{receipt.monitoring_cost_k:.2f} | rho={receipt.loan_correlation_rho:.2f} (Div Eff: {receipt.diversification_efficiency_pct * 100:.1f}%)")
    print("-" * 80)
    print("  Delegation vs Direct Lending Benchmarks:")
    print(f"    Duplicative Direct Cost (mK): ${receipt.direct_duplicative_cost:.2f}")
    print(f"    Unmonitored Debt Loss (D_dir):${receipt.direct_unmonitored_cost:.2f}")
    print(f"    Delegation Cost d_N:          ${receipt.delegation_cost_d_n:.2f} (Promised Deposit H*: ${receipt.optimal_deposit_face_value:.2f})")
    print(f"    Delegated Bank Total (K+d_N): ${receipt.delegated_total_cost:.2f}")
    print(f"    Net Intermediation Surplus:   ${receipt.net_intermediation_surplus:+.2f} ({'VIABLE' if receipt.delegated_intermediation_viable else 'UNVIABLE'})")
    print("-" * 80)
    print(f"  Intermediation Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def miller_tax_command(args: argparse.Namespace) -> None:
    """CLI handler for Merton H. Miller (1977) Debt and Taxes Personal Clientele Engine."""
    import json
    from src.analytics.miller_debt_taxes import (
        calculate_miller_debt_taxes,
        evaluate_miller_tax_profile,
        persist_miller_tax_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    firm_val = getattr(args, "firm_value", None)
    debt = getattr(args, "debt", None)
    corp_tax = float(getattr(args, "corp_tax", 0.25) if getattr(args, "corp_tax", None) is not None else 0.25)
    eq_tax = float(getattr(args, "equity_tax", 0.12) if getattr(args, "equity_tax", None) is not None else 0.12)
    debt_tax = float(getattr(args, "debt_tax", 0.30) if getattr(args, "debt_tax", None) is not None else 0.30)

    try:
        if firm_val is not None or debt is not None:
            vu = float(firm_val) if firm_val is not None else 100.0
            bd = float(debt) if debt is not None else 40.0
            receipt = calculate_miller_debt_taxes(
                unlevered_firm_value=vu,
                debt_market_value=bd,
                corporate_tax_rate=corp_tax,
                personal_equity_tax_rate=eq_tax,
                personal_debt_tax_rate=debt_tax,
                ticker=ticker,
            )
        else:
            receipt = evaluate_miller_tax_profile(
                prices=[],
                ticker=ticker,
                corporate_tax_rate=corp_tax,
                personal_equity_tax_rate=eq_tax,
                personal_debt_tax_rate=debt_tax,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_miller_tax_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Miller Debt & Taxes evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Miller (1977) Debt & Taxes Personal Clientele Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Unlevered Value (V_U) / Debt:   ${receipt.unlevered_firm_value:.2f} | ${receipt.debt_market_value:.2f}")
    print(f"  Tax Rates (tau_c / ps / pd):    {receipt.corporate_tax_rate * 100:.1f}% | {receipt.personal_equity_tax_rate * 100:.1f}% | {receipt.personal_debt_tax_rate * 100:.1f}%")
    print("-" * 80)
    print("  Miller Personal Clientele Tax Arbitrage:")
    print(f"    Miller Leverage Gain Factor:  {receipt.miller_gain_factor * 100:+.2f}%")
    print(f"    Net Miller Tax Gain (G_L):    ${receipt.miller_leverage_gain:+.2f} (MM63 Shield: ${receipt.mm63_corporate_shield:.2f})")
    print(f"    Personal Tax Erosion:         ${receipt.personal_tax_erosion:+.2f}")
    print(f"    Break-Even Bond Bracket t_pd*:{receipt.breakeven_debt_tax_rate * 100:.2f}% (Clientele: {receipt.investor_clientele})")
    print(f"    Market Clearing Bond Yield:   {receipt.market_clearing_bond_yield * 100:.2f}% (+{receipt.tax_clientele_spread_bps:.1f} bps vs tax-free)")
    print("-" * 80)
    print(f"  Miller Tax Regime:              {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def campbell_cochrane_command(args: argparse.Namespace) -> None:
    """CLI handler for Campbell & Cochrane (1999) External Habit Formation Engine."""
    import json
    from src.analytics.campbell_cochrane_habit import (
        calculate_campbell_cochrane_habit,
        evaluate_campbell_cochrane_profile,
        persist_campbell_cochrane_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    gamma = float(getattr(args, "gamma", 2.0) if getattr(args, "gamma", None) is not None else 2.0)
    phi = float(getattr(args, "phi", 0.87) if getattr(args, "phi", None) is not None else 0.87)
    surplus = getattr(args, "surplus_ratio", None)

    try:
        if surplus is not None or getattr(args, "gamma", None) is not None:
            receipt = calculate_campbell_cochrane_habit(
                utility_curvature_gamma=gamma,
                habit_persistence_phi=phi,
                current_surplus_ratio=float(surplus) if surplus is not None else None,
                ticker=ticker,
            )
        else:
            receipt = evaluate_campbell_cochrane_profile(
                prices=[],
                ticker=ticker,
                utility_curvature_gamma=gamma,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_campbell_cochrane_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Campbell-Cochrane evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Campbell & Cochrane (1999) External Habit Formation Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Utility Curvature (gamma) / phi:{receipt.utility_curvature_gamma:.2f} | {receipt.habit_persistence_phi:.2f} (Half-Life: {receipt.habit_half_life_years:.2f} yrs)")
    print(f"  Surplus Ratio S_t (vs S_bar):   {receipt.current_surplus_ratio * 100:.2f}% (Steady: {receipt.steady_state_surplus_s_bar * 100:.2f}%, Max: {receipt.max_surplus_ratio_s_max * 100:.2f}%)")
    print("-" * 80)
    print("  Counter-Cyclical Risk Aversion & Asset Pricing:")
    print(f"    Local Relative Risk Aversion: {receipt.local_risk_aversion_rra:.2f}x (lambda: {receipt.sensitivity_lambda:.3f})")
    print(f"    Conditional Max Sharpe (SR):  {receipt.conditional_max_sharpe:.4f}")
    print(f"    Expected Equity Premium:      {receipt.expected_equity_premium * 100:.2f}% / yr")
    print(f"    Constant Real Risk-Free Rate: {receipt.implied_risk_free_rate * 100:.2f}% / yr")
    print("-" * 80)
    print(f"  Habit Cycle Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def term_structure_command(args: argparse.Namespace) -> None:
    """CLI handler for CIR (1985) & Vasicek (1977) Affine Term Structure Engine."""
    import json
    from src.analytics.cir_vasicek_term_structure import (
        calculate_affine_term_structure,
        persist_term_structure_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    r0 = float(getattr(args, "r0", 0.035) if getattr(args, "r0", None) is not None else 0.035)
    theta = float(getattr(args, "theta", 0.050) if getattr(args, "theta", None) is not None else 0.050)
    kappa = float(getattr(args, "kappa", 0.35) if getattr(args, "kappa", None) is not None else 0.35)
    sigma = float(getattr(args, "sigma", 0.04) if getattr(args, "sigma", None) is not None else 0.04)
    model_type = str(getattr(args, "model", "CIR") or "CIR").strip().upper()

    try:
        receipt = calculate_affine_term_structure(
            short_rate_r0=r0,
            long_run_mean_theta=theta,
            mean_reversion_kappa=kappa,
            rate_volatility_sigma=sigma,
            model_type=model_type,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_term_structure_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Term structure evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: CIR (1985) & Vasicek (1977) Affine Term Structure Engine")
    print("=" * 80)
    print(f"  Instrument / Ticker:            {receipt.ticker} ({receipt.model_type})")
    print(f"  Short Rate r0 / Long Mean theta:{receipt.short_rate_r0 * 100:.2f}% | {receipt.long_run_mean_theta * 100:.2f}% (kappa={receipt.mean_reversion_kappa:.2f}, sigma={receipt.rate_volatility_sigma * 100:.2f}%)")
    print(f"  Feller Ratio (2*k*theta/sig^2): {receipt.feller_ratio:.2f}x (Positivity Guaranteed: {receipt.feller_condition_satisfied})")
    print("-" * 80)
    print("  Zero-Coupon Yields & Discount Bond Prices:")
    print(f"    3M / 2Y / 5Y / 10Y / 30Y (%): {receipt.yield_3m * 100:.2f}% | {receipt.yield_2y * 100:.2f}% | {receipt.yield_5y * 100:.2f}% | {receipt.yield_10y * 100:.2f}% | {receipt.yield_30y * 100:.2f}%")
    print(f"    1Y / 2Y / 5Y / 10Y / 30Y P($):{receipt.bond_price_1y:.4f} | {receipt.bond_price_2y:.4f} | {receipt.bond_price_5y:.4f} | {receipt.bond_price_10y:.4f} | {receipt.bond_price_30y:.4f}")
    print(f"    10Y-2Y Curve Slope:           {receipt.term_slope_10y_2y_bps:+.2f} bps")
    print(f"    10Y Factor Duration B(10):    {receipt.duration_10y:.4f} | Jensen Convexity: -{receipt.convexity_adjustment_bps:.2f} bps")
    print("-" * 80)
    print(f"  Term Structure Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def binomial_option_command(args: argparse.Namespace) -> None:
    """CLI handler for Cox, Ross & Rubinstein (1979) Binomial Option Pricing Engine."""
    import json
    from src.analytics.crr_binomial_options import (
        calculate_crr_binomial_option,
        persist_binomial_option_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    spot = float(getattr(args, "spot", 100.0) if getattr(args, "spot", None) is not None else 100.0)
    strike = float(getattr(args, "strike", 100.0) if getattr(args, "strike", None) is not None else 100.0)
    maturity = float(getattr(args, "maturity", 1.0) if getattr(args, "maturity", None) is not None else 1.0)
    rate = float(getattr(args, "rate", 0.05) if getattr(args, "rate", None) is not None else 0.05)
    div_yield = float(getattr(args, "div_yield", 0.0) if getattr(args, "div_yield", None) is not None else 0.0)
    vol = float(getattr(args, "vol", 0.25) if getattr(args, "vol", None) is not None else 0.25)
    steps = int(getattr(args, "steps", 150) if getattr(args, "steps", None) is not None else 150)
    opt_type = str(getattr(args, "type", "PUT") or "PUT").strip().upper()
    style = str(getattr(args, "style", "AMERICAN") or "AMERICAN").strip().upper()

    try:
        receipt = calculate_crr_binomial_option(
            spot_price=spot,
            strike_price=strike,
            maturity_years=maturity,
            risk_free_rate=rate,
            dividend_yield=div_yield,
            volatility=vol,
            steps=steps,
            option_type=opt_type,
            exercise_style=style,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_binomial_option_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Binomial option evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Cox, Ross & Rubinstein (1979) Binomial Option Pricing Engine")
    print("=" * 80)
    print(f"  Contract / Ticker:              {receipt.ticker} ({receipt.exercise_style} {receipt.option_type})")
    print(f"  Spot S0 / Strike K / T (yrs):   ${receipt.spot_price:.2f} | ${receipt.strike_price:.2f} | {receipt.maturity_years:.2f}y")
    print(f"  Vol / Rate r / Div q / Steps N: {receipt.volatility * 100:.2f}% | {receipt.risk_free_rate * 100:.2f}% | {receipt.dividend_yield * 100:.2f}% | {receipt.steps}")
    print(f"  Lattice Factors (u / d / p):    {receipt.up_factor_u:.4f} | {receipt.down_factor_d:.4f} | p={receipt.risk_neutral_prob_p:.4f}")
    print("-" * 80)
    print("  Valuation, Early-Exercise Decomposition & Lattice Greeks:")
    print(f"    Fair Option Value:            ${receipt.option_price:.4f} (BSM Euro Ref: ${receipt.black_scholes_benchmark:.4f}, Err: ${receipt.discretization_error_vs_bsm:.4f})")
    print(f"    American vs European Value:   ${receipt.american_price:.4f} vs ${receipt.european_price:.4f}")
    print(f"    Early-Exercise Premium:       ${receipt.early_exercise_premium:.4f} ({receipt.early_exercise_nodes} exercise nodes)")
    print(f"    Greeks (Delta/Gamma/Theta):   {receipt.delta:+.4f} | {receipt.gamma:.4f} | {receipt.theta_annual:+.4f}/yr")
    print("-" * 80)
    print(f"  Exercise Regime:                {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def margrabe_exchange_command(args: argparse.Namespace) -> None:
    """CLI handler for William Margrabe (1978) Exchange Option & Relative-Performance Engine."""
    import json
    from src.analytics.margrabe_exchange_option import (
        calculate_margrabe_exchange_option,
        persist_margrabe_exchange_record,
    )

    try:
        t1 = validate_ticker(args.asset1)
        t2 = validate_ticker(args.asset2)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    s1 = float(getattr(args, "s1", 100.0) if getattr(args, "s1", None) is not None else 100.0)
    s2 = float(getattr(args, "s2", 100.0) if getattr(args, "s2", None) is not None else 100.0)
    v1 = float(getattr(args, "vol1", 0.25) if getattr(args, "vol1", None) is not None else 0.25)
    v2 = float(getattr(args, "vol2", 0.20) if getattr(args, "vol2", None) is not None else 0.20)
    q1 = float(getattr(args, "div1", 0.01) if getattr(args, "div1", None) is not None else 0.01)
    q2 = float(getattr(args, "div2", 0.015) if getattr(args, "div2", None) is not None else 0.015)
    rho = float(getattr(args, "rho", 0.50) if getattr(args, "rho", None) is not None else 0.50)
    maturity = float(getattr(args, "maturity", 1.0) if getattr(args, "maturity", None) is not None else 1.0)

    try:
        receipt = calculate_margrabe_exchange_option(
            spot_asset1=s1,
            spot_asset2=s2,
            vol_asset1=v1,
            vol_asset2=v2,
            div_yield_asset1=q1,
            div_yield_asset2=q2,
            correlation_rho=rho,
            maturity_years=maturity,
            asset1_ticker=t1,
            asset2_ticker=t2,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_margrabe_exchange_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Margrabe exchange option evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: William Margrabe (1978) Exchange Option & Relative-Performance Engine")
    print("=" * 80)
    print(f"  Asset Exchange Pair:            {receipt.asset1_ticker} vs {receipt.asset2_ticker} (Maturity: {receipt.maturity_years:.2f}y)")
    print(f"  Spots (S1 / S2) & Vols:         ${receipt.spot_asset1:.2f} / ${receipt.spot_asset2:.2f} | {receipt.vol_asset1 * 100:.2f}% / {receipt.vol_asset2 * 100:.2f}% (rho={receipt.correlation_rho:+.2f})")
    print(f"  Composite Spread Vol (rel):     {receipt.composite_volatility * 100:.2f}%")
    print("-" * 80)
    print("  Relative Valuation & Hedge Sensitivities:")
    print(f"    Exchange Option Value:        ${receipt.exchange_option_value:.4f} ({receipt.normalized_switch_premium_pct:.2f}% switch premium)")
    print(f"    Intrinsic Forward / Time Val: ${receipt.intrinsic_forward_bound:.4f} | ${receipt.time_switching_value:.4f}")
    print(f"    Hedge Deltas (D1 / D2):       {receipt.delta_asset1:+.4f} {receipt.asset1_ticker} | {receipt.delta_asset2:+.4f} {receipt.asset2_ticker}")
    print(f"    Rel Vega / Corr Sensitivity:  ${receipt.relative_vega:.4f} | ${receipt.correlation_sensitivity:+.4f} (Outperf P={receipt.outperformance_prob * 100:.2f}%)")
    print("-" * 80)
    print(f"  Pair Exchange Regime:           {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def black_cox_command(args: argparse.Namespace) -> None:
    """CLI handler for Black & Cox (1976) First-Passage Structural Credit & Safety Covenant Engine."""
    import json
    from src.analytics.black_cox_covenants import (
        calculate_black_cox_covenants,
        persist_black_cox_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    v0 = float(getattr(args, "v0", 150.0) if getattr(args, "v0", None) is not None else 150.0)
    f_debt = float(getattr(args, "debt", 100.0) if getattr(args, "debt", None) is not None else 100.0)
    k_cov = float(getattr(args, "covenant_k", 80.0) if getattr(args, "covenant_k", None) is not None else 80.0)
    gamma = float(getattr(args, "gamma", 0.03) if getattr(args, "gamma", None) is not None else 0.03)
    maturity = float(getattr(args, "maturity", 5.0) if getattr(args, "maturity", None) is not None else 5.0)
    vol = float(getattr(args, "vol", 0.28) if getattr(args, "vol", None) is not None else 0.28)
    rate = float(getattr(args, "rate", 0.045) if getattr(args, "rate", None) is not None else 0.045)

    try:
        receipt = calculate_black_cox_covenants(
            asset_value_v0=v0,
            debt_face_f=f_debt,
            covenant_level_k=k_cov,
            covenant_growth_gamma=gamma,
            maturity_years=maturity,
            asset_volatility=vol,
            risk_free_rate=rate,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_black_cox_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Black-Cox covenant evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Black & Cox (1976) First-Passage Structural Credit & Safety Covenant Engine")
    print("=" * 80)
    print(f"  Issuer / Ticker:                {receipt.ticker} (Breached: {receipt.covenant_breached_at_inception})")
    print(f"  Assets V0 / Debt F / Cov K:     ${receipt.asset_value_v0:.2f} | ${receipt.debt_face_f:.2f} | ${receipt.covenant_level_k:.2f} (H0=${receipt.initial_barrier_h0:.2f})")
    print(f"  Maturity T / Asset Vol / gamma: {receipt.maturity_years:.2f}y | {receipt.asset_volatility * 100:.2f}% | {receipt.covenant_growth_gamma * 100:.2f}%")
    print("-" * 80)
    print("  Safety Covenant Valuation & First-Passage Default Risk:")
    print(f"    Down-and-Out Equity E_BC:     ${receipt.black_cox_equity_value:.2f} (vs Merton: ${receipt.merton_equity_value:.2f}, Transfer: ${receipt.covenant_equity_transfer:.2f})")
    print(f"    Covenant Debt Value D_BC:     ${receipt.black_cox_debt_value:.2f} (vs Merton: ${receipt.merton_debt_value:.2f})")
    print(f"    Credit Spread (BC vs Merton): {receipt.black_cox_credit_spread_bps:.2f} bps vs {receipt.merton_credit_spread_bps:.2f} bps")
    print(f"    Covenant Spread Savings:      {receipt.covenant_spread_savings_bps:.2f} bps")
    print(f"    First-Passage / Total PD:     {receipt.first_passage_barrier_pd * 100:.2f}% | {receipt.total_default_prob * 100:.2f}% (Merton Term PD: {receipt.merton_terminal_pd * 100:.2f}%)")
    print(f"    Distance to Barrier (sigma):  {receipt.distance_to_covenant_barrier:.2f}x (Pre-Mat Share: {receipt.pre_maturity_default_share * 100:.1f}%)")
    print("-" * 80)
    print(f"  Credit Covenant Regime:         {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
