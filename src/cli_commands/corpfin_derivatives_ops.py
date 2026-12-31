"""Corporate finance, capital structure, and derivatives pricing CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def myers_majluf_command(args: argparse.Namespace) -> None:
    """CLI handler for Stewart C. Myers & Nicholas S. Majluf (1984) Pecking Order Engine."""
    import json
    from src.analytics.myers_majluf_pecking_order import (
        calculate_myers_majluf_equilibrium,
        evaluate_myers_majluf_profile,
        persist_myers_majluf_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    assets = getattr(args, "assets", None)
    outlay = getattr(args, "outlay", None)
    payoff = getattr(args, "payoff", None)
    slack = getattr(args, "cash_slack", None)
    spread = getattr(args, "info_spread", None)
    slack_val = float(slack) if slack is not None else 10.0
    spread_val = float(spread) if spread is not None else 0.15

    try:
        if assets is not None and outlay is not None and payoff is not None:
            a_val = float(assets)
            p_val = a_val / (1.0 + spread_val)
            receipt = calculate_myers_majluf_equilibrium(
                assets_in_place_true=a_val,
                assets_market_price=p_val,
                project_outlay=float(outlay),
                project_payoff=float(payoff),
                cash_slack=slack_val,
                information_asymmetry_spread=spread_val,
                ticker=ticker,
            )
        else:
            receipt = evaluate_myers_majluf_profile(
                prices=[],
                ticker=ticker,
                cash_slack=slack_val,
                capex_outlay=float(outlay) if outlay is not None else None,
                info_spread=spread_val,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_myers_majluf_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Myers-Majluf evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Myers & Majluf (1984) Pecking Order & Dilution Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Assets in Place (True Value A): ${receipt.assets_in_place_true:.2f}")
    print(f"  Market Price (P):               ${receipt.assets_market_price:.2f}")
    print(f"  Information Asymmetry Spread:   {receipt.information_asymmetry_spread * 100:.1f}% (Undervaluation: ${receipt.undervaluation_wedge:.2f})")
    print("-" * 80)
    print("  Project Investment & Financial Slack:")
    print(f"    Project Investment Outlay (I): ${receipt.project_outlay:.2f}")
    print(f"    Expected Terminal Payoff (B):  ${receipt.project_payoff:.2f}")
    print(f"    Project Net Present Value:     ${receipt.project_npv:+.2f}")
    print(f"    Internal Cash Slack (C):       ${receipt.cash_slack:.2f}")
    print(f"    External Financing Needed:     ${receipt.external_financing_needed:.2f} ({receipt.financing_source})")
    print("-" * 80)
    print("  Equity Offering Dilution & Underinvestment Status:")
    print(f"    Dilution Transfer to New Shs:  ${receipt.dilution_transfer:.2f}")
    print(f"    Net Old Shareholder Gain:      ${receipt.net_old_shareholder_gain:+.2f}")
    print(f"    Underinvestment Trap:          {'YES (REJECTED POSITIVE NPV)' if receipt.underinvestment_triggered else 'NO (INVESTMENT PROCEEDS)'}")
    print(f"    Offering Lemons Markdown:      -${receipt.equity_lemons_discount_dollar:.2f} (-{receipt.equity_lemons_discount_pct * 100:.2f}%)")
    print("-" * 80)
    print(f"  Myers-Majluf Regime:            {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def breeden_litzenberger_command(args: argparse.Namespace) -> None:
    """CLI handler for Breeden & Litzenberger (1978) Arrow-Debreu State Price & RND Engine."""
    import json
    from src.analytics.breeden_litzenberger_rnd import (
        calculate_breeden_litzenberger_rnd,
        evaluate_breeden_litzenberger_profile,
        generate_skewed_call_surface,
        persist_breeden_litzenberger_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    spot = getattr(args, "spot", None)
    vol_skew = float(getattr(args, "vol_skew", 0.22) if getattr(args, "vol_skew", None) is not None else 0.22)
    vol_smile = float(getattr(args, "vol_smile", 0.04) if getattr(args, "vol_smile", None) is not None else 0.04)
    rate = float(getattr(args, "rate", 0.04) if getattr(args, "rate", None) is not None else 0.04)
    expiry = float(getattr(args, "expiry", 0.25) if getattr(args, "expiry", None) is not None else 0.25)
    num_strikes = int(getattr(args, "num_strikes", 49) if getattr(args, "num_strikes", None) is not None else 49)

    try:
        if spot is not None:
            s0 = float(spot)
            strikes, calls = generate_skewed_call_surface(
                spot_price=s0,
                atm_vol=0.25,
                vol_skew=vol_skew,
                vol_smile=vol_smile,
                risk_free_rate=rate,
                time_to_expiry=expiry,
                num_strikes=num_strikes,
            )
            receipt = calculate_breeden_litzenberger_rnd(
                spot_price=s0,
                strikes=strikes,
                call_prices=calls,
                risk_free_rate=rate,
                time_to_expiry=expiry,
                ticker=ticker,
            )
        else:
            receipt = evaluate_breeden_litzenberger_profile(
                prices=[],
                ticker=ticker,
                vol_skew=vol_skew,
                vol_smile=vol_smile,
                risk_free_rate=rate,
                time_to_expiry=expiry,
                num_strikes=num_strikes,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_breeden_litzenberger_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Breeden-Litzenberger evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Breeden & Litzenberger (1978) Arrow-Debreu State Prices & RND Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Spot Price (S_0):               ${receipt.spot_price:.2f} (Strikes: {receipt.num_strikes})")
    print(f"  Risk-Free Rate / Expiry (r, T): {receipt.risk_free_rate * 100:.2f}% | {receipt.time_to_expiry:.2f} yrs")
    print(f"  Theoretical Forward (F_0):      ${receipt.theoretical_forward:.2f}")
    print("-" * 80)
    print("  Recovered Risk-Neutral Density (RND) Moments:")
    print(f"    Risk-Neutral Mean E^Q[S_T]:   ${receipt.rnd_mean:.2f}")
    print(f"    Risk-Neutral Std Dev:         ${receipt.rnd_std:.2f} (Implied Vol: {receipt.rnd_implied_vol * 100:.2f}%)")
    print(f"    Risk-Neutral Skewness:        {receipt.rnd_skewness:+.3f}")
    print(f"    Risk-Neutral Kurtosis:        {receipt.rnd_kurtosis:.3f}")
    print("-" * 80)
    print("  Arrow-Debreu State Prices & Tail Crash Risk:")
    print(f"    Left Tail Mass (< -10%):      {receipt.left_tail_prob_10pct * 100:.2f}%")
    print(f"    Right Tail Mass (> +10%):     {receipt.right_tail_prob_10pct * 100:.2f}%")
    print(f"    Peak State Price p(K*):       ${receipt.peak_state_price:.5f} at Strike ${receipt.peak_state_strike:.2f}")
    print(f"    Raw Mass / Integral Check:    {receipt.raw_probability_mass:.4f} / {receipt.normalized_integral:.4f}")
    print(f"    Butterfly Arbitrage Check:    {'DETECTED (' + str(receipt.butterfly_violation_count) + ' violations)' if receipt.butterfly_arbitrage_detected else 'CLEAN (Convex)'}")
    print("-" * 80)
    print(f"  Breeden-Litzenberger Regime:    {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def aghion_bolton_command(args: argparse.Namespace) -> None:
    """CLI handler for Aghion & Bolton (1992) / Hart & Moore (1994) Control Rights Engine."""
    import json
    from src.analytics.aghion_bolton_control_rights import (
        calculate_aghion_bolton_equilibrium,
        evaluate_aghion_bolton_profile,
        persist_aghion_bolton_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    cash_flow = getattr(args, "cash_flow", None)
    debt = getattr(args, "debt", None)
    liquidation = getattr(args, "liquidation", None)
    private_benefit = getattr(args, "private_benefit", None)
    creditor_power = getattr(args, "creditor_power", None)

    pb_val = float(private_benefit) if private_benefit is not None else 15.0
    cp_val = float(creditor_power) if creditor_power is not None else 0.50

    try:
        if cash_flow is not None and debt is not None:
            liq_val = float(liquidation) if liquidation is not None else 50.0
            receipt = calculate_aghion_bolton_equilibrium(
                cash_flow=float(cash_flow),
                debt_face_value=float(debt),
                liquidation_value=liq_val,
                private_benefit=pb_val,
                creditor_bargaining_power=cp_val,
                ticker=ticker,
            )
        else:
            receipt = evaluate_aghion_bolton_profile(
                prices=[],
                ticker=ticker,
                creditor_power=cp_val,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_aghion_bolton_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Aghion-Bolton evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Aghion & Bolton (1992) / Hart & Moore (1994) Control Rights Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Realized Cash Flow (y):         ${receipt.realized_cash_flow:.2f}")
    print(f"  Contractual Debt Face Value (D):${receipt.debt_face_value:.2f}")
    print(f"  Liquidation Threat Value (L):   ${receipt.liquidation_value:.2f} | Private Benefit (B): ${receipt.private_benefit:.2f}")
    print(f"  Creditor Bargaining Power (a):  {receipt.creditor_bargaining_power * 100:.1f}%")
    print("-" * 80)
    print("  State-Contingent Control & Debt Renegotiation:")
    print(f"    Residual Control Holder:      {receipt.contractual_control_holder}")
    print(f"    Strategic Default Triggered:  {'YES (HARTS-MOORE RENEGOTIATION)' if receipt.strategic_default_triggered else 'NO'}")
    print(f"    Efficient Liquidation:        {'YES (FORECLOSURE)' if receipt.liquidation_triggered else 'NO (CONTINUATION)'}")
    print(f"    Renegotiated Debt Service D*: ${receipt.renegotiated_debt_service:.2f} (Haircut: {receipt.debt_haircut_pct * 100:.2f}%)")
    print("-" * 80)
    print("  Surplus Allocation:")
    print(f"    Creditor Recovery Payoff:     ${receipt.creditor_payoff:.2f}")
    print(f"    Entrepreneur / Equity Payoff: ${receipt.entrepreneur_payoff:.2f}")
    print(f"    Total Realized Surplus:       ${receipt.total_surplus_realized:.2f} (First-Best: ${receipt.first_best_surplus:.2f})")
    print("-" * 80)
    print(f"  Governance Regime:              {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def leland_command(args: argparse.Namespace) -> None:
    """CLI handler for Hayne E. Leland (1994) Endogenous Default & Optimal Capital Structure Engine."""
    import json
    from src.analytics.leland_endogenous_default import (
        calculate_leland_equilibrium,
        evaluate_leland_profile,
        persist_leland_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    asset_value = getattr(args, "asset_value", None)
    vol = float(getattr(args, "volatility", 0.25) if getattr(args, "volatility", None) is not None else 0.25)
    rate = float(getattr(args, "rate", 0.05) if getattr(args, "rate", None) is not None else 0.05)
    tax_rate = float(getattr(args, "tax_rate", 0.25) if getattr(args, "tax_rate", None) is not None else 0.25)
    b_cost = float(getattr(args, "bankruptcy_cost", 0.35) if getattr(args, "bankruptcy_cost", None) is not None else 0.35)
    coupon = getattr(args, "coupon", None)

    try:
        if asset_value is not None:
            coupon_val = float(coupon) if coupon is not None else 4.0
            receipt = calculate_leland_equilibrium(
                asset_value=float(asset_value),
                asset_volatility=vol,
                risk_free_rate=rate,
                corporate_tax_rate=tax_rate,
                bankruptcy_cost_alpha=b_cost,
                coupon=coupon_val,
                ticker=ticker,
            )
        else:
            receipt = evaluate_leland_profile(
                prices=[],
                ticker=ticker,
                corporate_tax_rate=tax_rate,
                bankruptcy_cost_alpha=b_cost,
                risk_free_rate=rate,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_leland_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Leland evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Leland (1994) Endogenous Default & Optimal Capital Structure Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Unlevered Asset Value (V):      ${receipt.asset_value:.2f} (sigma: {receipt.asset_volatility * 100:.1f}%, r: {receipt.risk_free_rate * 100:.2f}%)")
    print(f"  Tax Rate (tau) / Bankr Cost (a):{receipt.corporate_tax_rate * 100:.1f}% | {receipt.bankruptcy_cost_alpha * 100:.1f}%")
    print(f"  Perpetual Coupon Rate (C):      ${receipt.contractual_coupon:.2f}")
    print("-" * 80)
    print("  Endogenous Default & Structural Claims:")
    print(f"    Endogenous Default Barrier V_B:${receipt.endogenous_default_barrier:.2f} ({'DEFAULT TRIGGERED' if receipt.default_triggered else 'SOLVENT'})")
    print(f"    Default Claim PV (V/V_B)^(-X):{receipt.default_probability_pv:.4f}")
    print(f"    Risky Debt Value D(V):        ${receipt.debt_value:.2f} (Credit Spread: {receipt.credit_spread_bps:.1f} bps)")
    print(f"    Equity Value E(V):            ${receipt.equity_value:.2f}")
    print(f"    Tax Shield / Bankruptcy Loss: +${receipt.tax_shield_value:.2f} / -${receipt.bankruptcy_cost_value:.2f}")
    print("-" * 80)
    print("  Optimal Capital Structure Tradeoff:")
    print(f"    Levered Firm Value v(V):      ${receipt.levered_firm_value:.2f} (Leverage: {receipt.leverage_ratio * 100:.2f}%)")
    print(f"    Optimal Coupon (C*):          ${receipt.optimal_coupon:.2f} (Optimal Firm Value v*: ${receipt.optimal_firm_value:.2f})")
    print(f"    Optimal Target Leverage (L*): {receipt.optimal_leverage_ratio * 100:.2f}%")
    print("-" * 80)
    print(f"  Leland Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def hansen_jagannathan_command(args: argparse.Namespace) -> None:
    """CLI handler for Hansen & Jagannathan (1991, 1997) SDF Volatility Bounds Engine."""
    import json
    from src.analytics.hansen_jagannathan_bounds import (
        evaluate_hansen_jagannathan_profile,
        persist_hansen_jagannathan_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    risk_aversion = float(getattr(args, "risk_aversion", 5.0) if getattr(args, "risk_aversion", None) is not None else 5.0)
    beta = float(getattr(args, "beta", 0.99) if getattr(args, "beta", None) is not None else 0.99)
    rf = float(getattr(args, "rate", 0.04) if getattr(args, "rate", None) is not None else 0.04)

    try:
        receipt = evaluate_hansen_jagannathan_profile(
            prices=[],
            ticker=ticker,
            risk_aversion=risk_aversion,
            discount_beta=beta,
            risk_free_annual=rf,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_hansen_jagannathan_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Hansen-Jagannathan evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hansen & Jagannathan (1991, 1997) SDF Volatility Bounds Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Test Assets / Sessions:         {receipt.num_assets} basis assets | {receipt.num_observations} observations")
    print(f"  Max Tangency Sharpe Ratio (Ann):{receipt.max_sharpe_annualized:.3f} (Period: {receipt.max_sharpe_period:.4f})")
    print("-" * 80)
    print("  Stochastic Discount Factor (SDF) Admissibility:")
    print(f"    Candidate SDF Mean E[m]:      {receipt.candidate_sdf_mean:.6f}")
    print(f"    Candidate SDF Std sigma(m):   {receipt.candidate_sdf_std:.6f}")
    print(f"    HJ Volatility Lower Bound:    {receipt.hj_volatility_bound:.6f} (sigma(m)/E[m]: {receipt.hj_dispersion_ratio:.4f})")
    print(f"    HJ Bound Satisfied:           {'PASS (ADMISSIBLE)' if receipt.hj_bound_satisfied else 'FAIL (EQUITY PREMIUM PUZZLE)'}")
    print("-" * 80)
    print("  Pricing Kernel Misspecification (HJ-Distance):")
    print(f"    HJ-Distance (delta_HJ):       {receipt.hj_distance:.6f}")
    print(f"    Mean Abs Pricing Error:       {receipt.mean_abs_pricing_error:.6f}")
    print(f"    Implied Min CRRA Gamma:       {receipt.implied_min_risk_aversion:.2f}")
    print("-" * 80)
    print(f"  Hansen-Jagannathan Regime:      {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def jensen_meckling_command(args: argparse.Namespace) -> None:
    """CLI handler for Jensen & Meckling (1976) Agency Costs & Asset Substitution Engine."""
    import json
    from src.analytics.jensen_meckling_agency import (
        calculate_jensen_meckling_equilibrium,
        evaluate_jensen_meckling_profile,
        persist_jensen_meckling_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    firm_value = getattr(args, "firm_value", None)
    alpha = float(getattr(args, "alpha", 0.40) if getattr(args, "alpha", None) is not None else 0.40)
    debt = getattr(args, "debt", None)
    safe_vol = float(getattr(args, "safe_vol", 0.20) if getattr(args, "safe_vol", None) is not None else 0.20)
    risky_vol = float(getattr(args, "risky_vol", 0.55) if getattr(args, "risky_vol", None) is not None else 0.55)
    npv_disc = float(getattr(args, "npv_discount", 0.06) if getattr(args, "npv_discount", None) is not None else 0.06)

    try:
        if firm_value is not None or debt is not None:
            v0 = float(firm_value) if firm_value is not None else 100.0
            d_val = float(debt) if debt is not None else 75.0
            receipt = calculate_jensen_meckling_equilibrium(
                firm_potential_value=v0,
                insider_ownership_alpha=alpha,
                debt_face_value=d_val,
                safe_volatility=safe_vol,
                risky_volatility=risky_vol,
                risky_npv_discount_pct=npv_disc,
                ticker=ticker,
            )
        else:
            receipt = evaluate_jensen_meckling_profile(
                prices=[],
                ticker=ticker,
                insider_alpha=alpha,
                risky_volatility=risky_vol,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_jensen_meckling_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Jensen-Meckling evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Jensen & Meckling (1976) Agency Costs & Asset Substitution Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Firm Value Potential (V_0):     ${receipt.firm_potential_value:.2f} | Debt Face (D): ${receipt.debt_face_value:.2f}")
    print(f"  Insider Equity Stake (alpha):   {receipt.insider_ownership_alpha * 100:.1f}%")
    print(f"  Safe vs Risky Volatility:       {receipt.safe_volatility * 100:.1f}% vs {receipt.risky_volatility * 100:.1f}%")
    print("-" * 80)
    print("  Agency Costs of Outside Equity (Perk Consumption):")
    print(f"    First-Best Perks F*(1):       ${receipt.optimal_perk_consumption:.2f}")
    print(f"    Induced Perks F*(alpha):      ${receipt.actual_perk_consumption:.2f}")
    print(f"    Deadweight Equity Agency Loss:${receipt.equity_agency_loss:.2f}")
    print("-" * 80)
    print("  Agency Costs of Debt (Asset Substitution / Risk-Shifting):")
    print(f"    Safe Equity vs Risky Equity:  ${receipt.safe_equity_value:.2f} vs ${receipt.risky_equity_value:.2f}")
    print(f"    Risk-Shifting Triggered:      {'YES (CREDITOR EXPROPRIATION)' if receipt.risk_shifting_triggered else 'NO (PRUDENT OPERATING CHOICE)'}")
    print(f"    Creditor Wealth Expropriated: ${receipt.creditor_wealth_expropriation:.2f}")
    print(f"    Asset Substitution Loss:      ${receipt.asset_substitution_loss:.2f}")
    print(f"    Total Agency Cost:            ${receipt.total_agency_cost:.2f} ({receipt.agency_cost_pct_of_value * 100:.2f}% of V_0)")
    print("-" * 80)
    print(f"  Jensen-Meckling Regime:         {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def heston_vol_command(args: argparse.Namespace) -> None:
    """CLI handler for Steven L. Heston (1993) Stochastic Volatility Option Pricing Engine."""
    import json
    from src.analytics.heston_stochastic_vol import (
        calculate_heston_pricing,
        evaluate_heston_profile,
        persist_heston_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    spot = getattr(args, "spot", None)
    strike = getattr(args, "strike", None)
    xi = float(getattr(args, "xi", 0.35) if getattr(args, "xi", None) is not None else 0.35)
    rho = float(getattr(args, "rho", -0.65) if getattr(args, "rho", None) is not None else -0.65)
    kappa = float(getattr(args, "kappa", 2.0) if getattr(args, "kappa", None) is not None else 2.0)
    theta = float(getattr(args, "theta", 0.04) if getattr(args, "theta", None) is not None else 0.04)
    v0 = float(getattr(args, "v0", 0.04) if getattr(args, "v0", None) is not None else 0.04)
    rate = float(getattr(args, "rate", 0.04) if getattr(args, "rate", None) is not None else 0.04)
    expiry = float(getattr(args, "expiry", 0.50) if getattr(args, "expiry", None) is not None else 0.50)

    try:
        if spot is not None:
            s0 = float(spot)
            k_val = float(strike) if strike is not None else s0
            receipt = calculate_heston_pricing(
                spot_price=s0,
                strike_price=k_val,
                risk_free_rate=rate,
                time_to_expiry=expiry,
                initial_variance=v0,
                long_run_variance=theta,
                mean_reversion_kappa=kappa,
                vol_of_vol_xi=xi,
                spot_vol_corr_rho=rho,
                ticker=ticker,
            )
        else:
            receipt = evaluate_heston_profile(
                prices=[],
                ticker=ticker,
                vol_of_vol_xi=xi,
                spot_vol_corr_rho=rho,
                time_to_expiry=expiry,
                risk_free_rate=rate,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_heston_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Heston stochastic vol evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Heston (1993) Stochastic Volatility Option Pricing Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Spot / Strike / Expiry:         ${receipt.spot_price:.2f} / ${receipt.strike_price:.2f} / {receipt.time_to_expiry:.2f} yrs")
    print(f"  Variance Dynamics (v0, th, kap):{receipt.initial_variance:.4f} | {receipt.long_run_variance:.4f} | {receipt.mean_reversion_kappa:.2f}")
    print(f"  Vol-of-Vol (xi) / Corr (rho):   {receipt.vol_of_vol_xi:.2f} | {receipt.spot_vol_corr_rho:+.2f}")
    print("-" * 80)
    print("  Semi-Closed-Form Option Valuations & Surface:")
    print(f"    Heston Call / Put Price:      ${receipt.heston_call_price:.4f} / ${receipt.heston_put_price:.4f}")
    print(f"    Black-Scholes Benchmark Call: ${receipt.bs_benchmark_call_price:.4f}")
    print(f"    Implied Vol (85%/ATM/115%):   {receipt.otm_put_implied_vol * 100:.2f}% | {receipt.atm_implied_vol * 100:.2f}% | {receipt.otm_call_implied_vol * 100:.2f}%")
    print(f"    Put-Call Skew Spread:         {receipt.volatility_skew_spread * 100:+.2f}% (Wings: {receipt.butterfly_wing_spread * 100:+.2f}%)")
    print(f"    Feller Stability (2k*th>xi2): {receipt.feller_ratio:.2f} ({'SATISFIED' if receipt.feller_condition_satisfied else 'VIOLATED'})")
    print("-" * 80)
    print(f"  Heston Regime:                  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def myers_overhang_command(args: argparse.Namespace) -> None:
    """CLI handler for Stewart C. Myers (1977) Debt Overhang & Real Growth Option Engine."""
    import json
    from src.analytics.myers_debt_overhang import (
        calculate_myers_debt_overhang,
        evaluate_myers_overhang_profile,
        persist_myers_overhang_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    assets = getattr(args, "assets", None)
    growth_pv = float(getattr(args, "growth_pv", 60.0) if getattr(args, "growth_pv", None) is not None else 60.0)
    outlay = float(getattr(args, "outlay", 40.0) if getattr(args, "outlay", None) is not None else 40.0)
    debt = getattr(args, "debt", None)

    try:
        if assets is not None or debt is not None:
            a0 = float(assets) if assets is not None else 100.0
            d_val = float(debt) if debt is not None else 95.0
            receipt = calculate_myers_debt_overhang(
                assets_in_place_pv=a0,
                growth_option_gross_pv=growth_pv,
                investment_outlay=outlay,
                debt_face_value=d_val,
                ticker=ticker,
            )
        else:
            receipt = evaluate_myers_overhang_profile(
                prices=[],
                ticker=ticker,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_myers_overhang_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Myers (1977) Debt Overhang evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Myers (1977) Debt Overhang & Real Growth Option Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Assets in Place (A_0):          ${receipt.assets_in_place_pv:.2f} | Debt Face (D): ${receipt.debt_face_value:.2f}")
    print(f"  Growth Option Gross PV (G_0):   ${receipt.growth_option_gross_pv:.2f} | Capex Outlay (I): ${receipt.investment_outlay:.2f}")
    print("-" * 80)
    print("  Growth Option Forfeiture & Underinvestment:")
    print(f"    First-Best Growth Value:      ${receipt.first_best_growth_value:.2f}")
    print(f"    Levered Growth Captured:      ${receipt.levered_growth_captured:.2f}")
    print(f"    Overhang Agency Loss:         ${receipt.overhang_agency_loss:.2f} ({receipt.overhang_severity_pct * 100:.1f}% destroyed)")
    print(f"    Overhang State Probability:   {receipt.overhang_probability * 100:.1f}% ({'TRIGGERED' if receipt.debt_overhang_triggered else 'OVERHANG-FREE'})")
    print("-" * 80)
    print("  Enterprise Value Conservation:")
    print(f"    Levered Equity Value E_0:     ${receipt.levered_equity_value:.2f}")
    print(f"    Levered Debt Value D_0:       ${receipt.levered_debt_value:.2f}")
    print(f"    Total Levered Firm Value:     ${receipt.levered_firm_value:.2f} (First-Best: ${receipt.first_best_firm_value:.2f})")
    print("-" * 80)
    print(f"  Debt Overhang Regime:           {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def holmstrom_tirole_command(args: argparse.Namespace) -> None:
    """CLI handler for Holmstrom & Tirole (1997) Pledgeable Income & Credit Rationing Engine."""
    import json
    from src.analytics.holmstrom_tirole_pledgeable import (
        calculate_holmstrom_tirole_equilibrium,
        evaluate_holmstrom_tirole_profile,
        persist_holmstrom_tirole_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    outlay = getattr(args, "outlay", None)
    net_worth = getattr(args, "net_worth", None)
    payoff = float(getattr(args, "payoff", 160.0) if getattr(args, "payoff", None) is not None else 160.0)
    b_priv = float(getattr(args, "private_benefit", 28.0) if getattr(args, "private_benefit", None) is not None else 28.0)

    try:
        if outlay is not None or net_worth is not None:
            i_val = float(outlay) if outlay is not None else 100.0
            a_val = float(net_worth) if net_worth is not None else 35.0
            receipt = calculate_holmstrom_tirole_equilibrium(
                investment_outlay=i_val,
                corporate_net_worth=a_val,
                success_payoff=payoff,
                private_benefit_unmonitored=b_priv,
                ticker=ticker,
            )
        else:
            receipt = evaluate_holmstrom_tirole_profile(
                prices=[],
                ticker=ticker,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_holmstrom_tirole_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Holmstrom-Tirole evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Holmstrom & Tirole (1997) Pledgeable Income & Credit Rationing Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Investment Outlay (I) / Cash (A):${receipt.investment_outlay:.2f} | ${receipt.corporate_net_worth:.2f}")
    print(f"  Success Payoff (R) / NPV:       ${receipt.success_payoff:.2f} | ${receipt.expected_project_npv:+.2f}")
    print(f"  Private Benefit (B vs b):       ${receipt.private_benefit_unmonitored:.2f} vs ${receipt.private_benefit_monitored:.2f} (Cost c=${receipt.monitoring_cost:.2f})")
    print("-" * 80)
    print("  Moral Hazard & Pledgeable Income Thresholds:")
    print(f"    Direct Pledgeable Income:     ${receipt.direct_pledgeable_income:.2f} ({receipt.pledgeable_share_of_payoff * 100:.1f}% pledgeable)")
    print(f"    Monitored Pledgeable Income:  ${receipt.monitored_pledgeable_income:.2f}")
    print(f"    Min Net Worth (Direct Market):${receipt.min_net_worth_direct:.2f}")
    print(f"    Min Net Worth (Bank Monitored):${receipt.min_net_worth_bank:.2f}")
    print("-" * 80)
    print("  Capital Access & Credit Crunch Diagnostics:")
    print(f"    Financing Tier:               {receipt.financing_tier}")
    print(f"    Credit Rationed:              {'YES (FUNDING SHORTFALL: $' + f'{receipt.funding_gap:.2f})' if receipt.credit_rationed else 'NO (FUNDABLE)'}")
    print(f"    Balance-Sheet Credit Mult:    {receipt.credit_multiplier:.2f}x")
    print("-" * 80)
    print(f"  Holmstrom-Tirole Regime:        {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def grossman_hart_command(args: argparse.Namespace) -> None:
    """CLI handler for Grossman & Hart (1980) Takeover Bids & Free-Rider Engine."""
    import json
    from src.analytics.grossman_hart_takeover import (
        calculate_grossman_hart_takeover,
        evaluate_grossman_hart_profile,
        persist_grossman_hart_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    status_quo = getattr(args, "status_quo", None)
    synergy = float(getattr(args, "synergy", 30.0) if getattr(args, "synergy", None) is not None else 30.0)
    cost = float(getattr(args, "bidding_cost", 10.0) if getattr(args, "bidding_cost", None) is not None else 10.0)
    dilution = float(getattr(args, "dilution", 14.0) if getattr(args, "dilution", None) is not None else 14.0)
    toehold = float(getattr(args, "toehold", 0.05) if getattr(args, "toehold", None) is not None else 0.05)

    try:
        if status_quo is not None:
            receipt = calculate_grossman_hart_takeover(
                status_quo_value=float(status_quo),
                restructuring_synergy=synergy,
                bidding_cost=cost,
                dilution_cap_phi=dilution,
                pre_bid_toehold_alpha=toehold,
                ticker=ticker,
            )
        else:
            receipt = evaluate_grossman_hart_profile(
                prices=[],
                ticker=ticker,
                dilution_pct=dilution / 100.0 if dilution > 1.0 else dilution,
                toehold_alpha=toehold,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_grossman_hart_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Grossman-Hart takeover evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Grossman & Hart (1980) Takeover Bids & Free-Rider Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Status Quo (q) / Post-Bid (v):  ${receipt.status_quo_value:.2f} -> ${receipt.post_takeover_value:.2f} (+${receipt.restructuring_synergy:.2f} synergy)")
    print(f"  Dilution Cap (phi) / Toehold:   ${receipt.dilution_cap_phi:.2f} | {receipt.pre_bid_toehold_alpha * 100:.1f}%")
    print(f"  Bidding Execution Cost (c):     ${receipt.bidding_cost:.2f}")
    print("-" * 80)
    print("  Free-Rider Tender Equilibrium:")
    print(f"    Free-Rider Equilibrium Bid:   ${receipt.equilibrium_tender_price:.2f} (Premium: +${receipt.target_bid_premium:.2f}, +{receipt.target_bid_premium_pct * 100:.1f}%)")
    print(f"    Bidder Net Profit:            ${receipt.bidder_net_profit:+.2f} ({'TAKEOVER SUCCEEDS' if receipt.takeover_succeeds else 'FAILED (FREE-RIDER PARALYSIS)'})")
    print(f"    Optimal Min Dilution Floor:   ${receipt.optimal_min_dilution:.2f} (0-Dilution Toehold: {receipt.breakeven_toehold_zero_phi * 100:.1f}%)")
    print(f"    Missed Social Synergy Loss:   ${receipt.missed_synergy_loss:.2f}")
    print("-" * 80)
    print(f"  Takeover Control Regime:        {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
