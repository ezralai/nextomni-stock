"""Disclosure, real options, liquidation, and portfolio insurance CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def kim_verrecchia_command(args: argparse.Namespace) -> None:
    """CLI handler for Kim & Verrecchia (1991, 1994) Differential Precision & Announcement Liquidity Engine."""
    import json
    from src.analytics.kim_verrecchia_liquidity import (
        calculate_kim_verrecchia_liquidity,
        persist_kim_verrecchia_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    prior_h = float(getattr(args, "prior_h", 4.0) if getattr(args, "prior_h", None) is not None else 4.0)
    pub_s = float(getattr(args, "pub_s", 2.0) if getattr(args, "pub_s", None) is not None else 2.0)
    priv_p = float(getattr(args, "priv_p", 3.0) if getattr(args, "priv_p", None) is not None else 3.0)
    dispersion = float(getattr(args, "dispersion", 1.5) if getattr(args, "dispersion", None) is not None else 1.5)
    abs_dp = float(getattr(args, "abs_dp", 0.04) if getattr(args, "abs_dp", None) is not None else 0.04)
    noise_u = float(getattr(args, "noise_u", 0.50) if getattr(args, "noise_u", None) is not None else 0.50)

    try:
        receipt = calculate_kim_verrecchia_liquidity(
            prior_precision_h=prior_h,
            public_signal_precision_s=pub_s,
            mean_private_precision_p=priv_p,
            precision_dispersion_sigma_p=dispersion,
            announcement_price_change_abs=abs_dp,
            noise_liquidity_sigma_u=noise_u,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_kim_verrecchia_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Kim-Verrecchia evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Kim & Verrecchia (1991, 1994) Differential Precision & Announcement Liquidity Engine")
    print("=" * 80)
    print(f"  Issuer / Ticker:                {receipt.ticker}")
    print(f"  Precisions (Prior h / Pub s / p): {receipt.prior_precision_h:.2f} | {receipt.public_signal_precision_s:.2f} | {receipt.mean_private_precision_p:.2f} (sigma_p={receipt.precision_dispersion_sigma_p:.2f})")
    print(f"  Surprise |Delta P| / Total Prec: {receipt.announcement_price_change_abs * 100:.2f}% | {receipt.total_posterior_precision:.2f} (alpha={receipt.price_response_alpha:.3f})")
    print("-" * 80)
    print("  Announcement Volume & Event-Window Adverse Selection:")
    print(f"    Expected Disclosure Volume:   {receipt.expected_announcement_volume:.6f} (Slope V/|dP|={receipt.volume_to_price_change_ratio:.4f})")
    print(f"    Differential Belief Ratio:    {receipt.belief_dispersion_ratio * 100:.2f}%")
    print(f"    Event Illiquidity lambda_KV:  {receipt.announcement_illiquidity_lambda:.4f} (Baseline: {receipt.baseline_illiquidity_lambda:.4f})")
    print(f"    Illiquidity Surge (KV 1994):  +{receipt.illiquidity_surge_bps:.2f} bps")
    print("-" * 80)
    print(f"  Disclosure Liquidity Regime:    {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def myers_rajan_command(args: argparse.Namespace) -> None:
    """CLI handler for Myers & Rajan (1998) Paradox of Liquidity Engine."""
    import json
    from src.analytics.myers_rajan_liquidity_paradox import (
        calculate_myers_rajan_paradox,
        persist_myers_rajan_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    c1 = float(getattr(args, "assets", 100.0) if getattr(args, "assets", None) is not None else 100.0)
    d2 = float(getattr(args, "continuation", 125.0) if getattr(args, "continuation", None) is not None else 125.0)
    alpha = float(getattr(args, "alpha", 0.75) if getattr(args, "alpha", None) is not None else 0.75)
    lam = float(getattr(args, "lambda_trans", 0.25) if getattr(args, "lambda_trans", None) is not None else 0.25)
    theta = float(getattr(args, "theta", 0.0) if getattr(args, "theta", None) is not None else 0.0)

    try:
        receipt = calculate_myers_rajan_paradox(
            invested_assets_c1=c1,
            continuation_value_d2=d2,
            asset_liquidity_alpha=alpha,
            transformation_friction_lambda=lam,
            insider_rent_share_theta=theta,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_myers_rajan_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Myers & Rajan evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Myers & Rajan (1998) Paradox of Liquidity Engine")
    print("=" * 80)
    print(f"  Firm / Ticker:                  {receipt.ticker} (Paradox Zone: {receipt.paradox_zone_active})")
    print(f"  Assets c1 / Continuation d2:    ${receipt.invested_assets_c1:.2f} | ${receipt.continuation_value_d2:.2f} (Rent theta={receipt.insider_rent_share_theta * 100:.1f}%)")
    print(f"  Liquidity alpha / Friction lam: {receipt.asset_liquidity_alpha * 100:.1f}% | {receipt.transformation_friction_lambda * 100:.1f}% (Optimal alpha*={receipt.optimal_liquidity_alpha_star * 100:.1f}%)")
    print("-" * 80)
    print("  Liquidation Collateral vs. Transformation Incentive Ceiling:")
    print(f"    Creditor Liquidation Bound:   ${receipt.liquidation_debt_capacity:.2f}")
    print(f"    Transformation Ceiling:       ${receipt.transformation_debt_ceiling:.2f}")
    print(f"    Binding Debt Capacity:        ${receipt.binding_debt_capacity:.2f} ({receipt.leverage_ratio_pct:.1f}% of c1, Peak: ${receipt.peak_debt_capacity:.2f})")
    print(f"    Paradox Capacity Loss:        ${receipt.paradox_capacity_loss:.2f} (Bank Short-Debt Req: {receipt.bank_monitoring_requirement_pct:.1f}%)")
    print("-" * 80)
    print(f"  Liquidity Governance Regime:    {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def hull_white_command(args: argparse.Namespace) -> None:
    """CLI handler for Hull & White (1990) No-Arbitrage Term Structure & Bond Option Engine."""
    import json
    from src.analytics.hull_white_bond_options import (
        calculate_hull_white_bond_option,
        persist_hull_white_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    r0 = float(getattr(args, "r0", 0.035) if getattr(args, "r0", None) is not None else 0.035)
    y_inf = float(getattr(args, "y_inf", 0.050) if getattr(args, "y_inf", None) is not None else 0.050)
    a_param = float(getattr(args, "a", 0.15) if getattr(args, "a", None) is not None else 0.15)
    sigma = float(getattr(args, "sigma", 0.015) if getattr(args, "sigma", None) is not None else 0.015)
    t_opt = float(getattr(args, "t_opt", 2.0) if getattr(args, "t_opt", None) is not None else 2.0)
    s_bond = float(getattr(args, "s_bond", 10.0) if getattr(args, "s_bond", None) is not None else 10.0)
    strike = float(getattr(args, "strike", 0.65) if getattr(args, "strike", None) is not None else 0.65)
    opt_type = str(getattr(args, "type", "CALL") or "CALL").strip().upper()

    try:
        receipt = calculate_hull_white_bond_option(
            short_rate_r0=r0,
            long_yield_y_inf=y_inf,
            mean_reversion_a=a_param,
            rate_volatility_sigma=sigma,
            option_maturity_t=t_opt,
            bond_maturity_s=s_bond,
            strike_k=strike,
            option_type=opt_type,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_hull_white_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Hull-White bond option evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hull & White (1990) No-Arbitrage Term Structure & Bond Option Engine")
    print("=" * 80)
    print(f"  Instrument / Ticker:            {receipt.ticker} (Zero-Coupon Bond {receipt.option_type})")
    print(f"  Rates (r0 / y_inf) & a / sig:   {receipt.short_rate_r0 * 100:.2f}% / {receipt.long_yield_y_inf * 100:.2f}% | a={receipt.mean_reversion_a:.2f} | sig={receipt.rate_volatility_sigma * 100:.2f}%")
    print(f"  Option Expiry T / Bond S / K:   {receipt.option_maturity_t:.2f}y | {receipt.bond_maturity_s:.2f}y | Strike K=${receipt.strike_k:.4f}")
    print("-" * 80)
    print("  No-Arbitrage Curve Fit & Closed-Form Bond Option Valuation:")
    print(f"    Market Discounts P(0,T / S):  ${receipt.discount_p_0_t:.4f} | ${receipt.discount_p_0_s:.4f} (Fit Err: {receipt.curve_fit_error_bps:.2f} bps)")
    print(f"    Forward Bond Price / Yield:   ${receipt.forward_bond_price:.4f} ({receipt.forward_yield_rate * 100:.2f}% | vol_p={receipt.bond_price_vol_sigma_p * 100:.2f}%)")
    print(f"    Selected Option Fair Value:   ${receipt.option_price:.4f} (Intrinsic: ${receipt.forward_intrinsic_value:.4f}, Time: ${receipt.time_value_premium:.4f})")
    print(f"    Bond Call / Put & Delta:      ${receipt.bond_call_price:.4f} | ${receipt.bond_put_price:.4f} (Spot Delta={receipt.spot_delta:+.4f})")
    print("-" * 80)
    print(f"  Rate Option Regime:             {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def modigliani_miller_command(args: argparse.Namespace) -> None:
    """CLI handler for Modigliani & Miller (1958, 1961, 1963) Capital Structure & Dividend Engine."""
    import json
    from src.analytics.modigliani_miller_corporate import (
        calculate_modigliani_miller_corporate,
        persist_modigliani_miller_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    ebit = float(getattr(args, "ebit", 20.0) if getattr(args, "ebit", None) is not None else 20.0)
    debt = float(getattr(args, "debt", 50.0) if getattr(args, "debt", None) is not None else 50.0)
    r0 = float(getattr(args, "r0", 0.10) if getattr(args, "r0", None) is not None else 0.10)
    rd = float(getattr(args, "rd", 0.05) if getattr(args, "rd", None) is not None else 0.05)
    tc = float(getattr(args, "tax_rate", 0.21) if getattr(args, "tax_rate", None) is not None else 0.21)
    k_inv = float(getattr(args, "reinvest", 0.40) if getattr(args, "reinvest", None) is not None else 0.40)
    roic = float(getattr(args, "roic", 0.14) if getattr(args, "roic", None) is not None else 0.14)
    payout = float(getattr(args, "payout", 0.60) if getattr(args, "payout", None) is not None else 0.60)

    try:
        receipt = calculate_modigliani_miller_corporate(
            ebit=ebit,
            debt_d=debt,
            unlevered_r0=r0,
            cost_of_debt_rd=rd,
            corporate_tax_rate_tc=tc,
            reinvestment_rate_k=k_inv,
            incremental_roic=roic,
            payout_ratio=payout,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_modigliani_miller_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Modigliani & Miller evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Modigliani & Miller (1958, 1961, 1963) Capital Structure & Dividend Engine")
    print("=" * 80)
    print(f"  Corporation / Ticker:           {receipt.ticker} (EBIT=${receipt.ebit:.2f}, NOPAT=${receipt.nopat:.2f})")
    print(f"  Debt D / Tax tc / Cost r0, rD:  ${receipt.debt_d:.2f} | {receipt.corporate_tax_rate_tc * 100:.1f}% | {receipt.unlevered_r0 * 100:.2f}%, {receipt.cost_of_debt_rd * 100:.2f}%")
    print(f"  Reinvest k / ROIC / Payout:     {receipt.reinvestment_rate_k * 100:.1f}% | {receipt.incremental_roic * 100:.2f}% | {receipt.payout_ratio * 100:.1f}%")
    print("-" * 80)
    print("  MM Propositions I/II, Tax Shield & PVGO Decomposition:")
    print(f"    Unlevered V_U + Tax Shield:   ${receipt.unlevered_value_vu:.2f} + ${receipt.tax_shield_pv:.2f} = V_L ${receipt.levered_value_vl:.2f}")
    print(f"    Levered Equity E_L / D-to-E:  ${receipt.levered_equity_el:.2f} ({receipt.debt_to_equity_ratio:.2f}x)")
    print(f"    Levered Cost of Equity (rE):  {receipt.levered_equity_cost_re * 100:.2f}%")
    print(f"    After-Tax WACC:               {receipt.wacc * 100:.2f}%")
    print(f"    Growth PVGO / MM Equity:      ${receipt.pvgo:+.2f} ({receipt.pvgo_share_pct:+.1f}% of V_total) -> ${receipt.mm_growth_equity_value:.2f}")
    print("-" * 80)
    print(f"  Corporate Valuation Regime:     {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def mcdonald_siegel_command(args: argparse.Namespace) -> None:
    """CLI handler for McDonald & Siegel (1986) Value of Waiting & Irreversible Investment Engine."""
    import json
    from src.analytics.mcdonald_siegel_waiting import (
        calculate_mcdonald_siegel_waiting,
        persist_mcdonald_siegel_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    v_val = float(getattr(args, "v", 130.0) if getattr(args, "v", None) is not None else 130.0)
    i_cost = float(getattr(args, "cost", 100.0) if getattr(args, "cost", None) is not None else 100.0)
    r_rate = float(getattr(args, "rate", 0.05) if getattr(args, "rate", None) is not None else 0.05)
    delta_y = float(getattr(args, "delta", 0.04) if getattr(args, "delta", None) is not None else 0.04)
    sigma = float(getattr(args, "vol", 0.28) if getattr(args, "vol", None) is not None else 0.28)

    try:
        receipt = calculate_mcdonald_siegel_waiting(
            project_value_v=v_val,
            investment_cost_i=i_cost,
            risk_free_rate_r=r_rate,
            dividend_shortfall_delta=delta_y,
            cashflow_volatility_sigma=sigma,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_mcdonald_siegel_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: McDonald & Siegel evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: McDonald & Siegel (1986) Value of Waiting & Irreversible Investment Engine")
    print("=" * 80)
    print(f"  Project / Ticker:               {receipt.ticker} (Invest Immediately: {receipt.invest_immediately})")
    print(f"  Value V / Cost I / Vol sigma:   ${receipt.project_value_v:.2f} | ${receipt.investment_cost_i:.2f} | {receipt.cashflow_volatility_sigma * 100:.2f}%")
    print(f"  Rate r / Shortfall delta / b1:  {receipt.risk_free_rate_r * 100:.2f}% | {receipt.dividend_shortfall_delta * 100:.2f}% | beta_1={receipt.characteristic_root_beta1:.3f}")
    print("-" * 80)
    print("  Hysteresis Hurdle & Optimal Investment Timing:")
    print(f"    Optimal Hurdle Trigger V*:    ${receipt.optimal_trigger_v_star:.2f} ({receipt.hysteresis_hurdle_multiple:.2f}x I, Cov={receipt.trigger_coverage_ratio * 100:.1f}%)")
    print(f"    Real Option Value F(V):       ${receipt.real_option_value_f:.2f} (Delta={receipt.waiting_option_delta:.3f})")
    print(f"    Naive Static NPV (V - I):     ${receipt.naive_static_npv:+.2f}")
    print(f"    Pure Value of Waiting:        ${receipt.pure_value_of_waiting:.2f}")
    print("-" * 80)
    print(f"  Investment Timing Regime:       {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def shleifer_vishny_liquidation_command(args: argparse.Namespace) -> None:
    """CLI handler for Shleifer & Vishny (1992) Liquidation Values & Debt Capacity Engine."""
    import json
    from src.analytics.shleifer_vishny_liquidation import (
        calculate_shleifer_vishny_liquidation,
        persist_shleifer_vishny_liquidation_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    v1 = float(getattr(args, "v1", 100.0) if getattr(args, "v1", None) is not None else 100.0)
    spec = float(getattr(args, "specificity", 0.40) if getattr(args, "specificity", None) is not None else 0.40)
    slack = float(getattr(args, "peer_slack", 0.35) if getattr(args, "peer_slack", None) is not None else 0.35)
    rho = float(getattr(args, "rho", 0.65) if getattr(args, "rho", None) is not None else 0.65)
    q_prob = float(getattr(args, "downturn_prob", 0.30) if getattr(args, "downturn_prob", None) is not None else 0.30)

    try:
        receipt = calculate_shleifer_vishny_liquidation(
            specialist_asset_value_v1=v1,
            asset_specificity_discount=spec,
            peer_debt_capacity_slack=slack,
            industry_correlation_rho=rho,
            downturn_prob_q=q_prob,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_shleifer_vishny_liquidation_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Shleifer & Vishny liquidation evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Shleifer & Vishny (1992) Liquidation Values & Debt Capacity Engine")
    print("=" * 80)
    print(f"  Issuer / Ticker:                {receipt.ticker} (Specialist Value V1=${receipt.specialist_asset_value_v1:.2f}, Outsider V2=${receipt.outside_buyer_value_v2:.2f})")
    print(f"  Specificity delta / Peer Slack: {receipt.asset_specificity_discount * 100:.1f}% | {receipt.peer_debt_capacity_slack * 100:.1f}% (Industry rho={receipt.industry_correlation_rho:.2f}, q={receipt.downturn_prob_q:.2f})")
    print("-" * 80)
    print("  Equilibrium Liquidation & Ex-Ante Debt Capacity:")
    print(f"    Idiosyncratic / Downturn Liq: ${receipt.idiosyncratic_liquidation_price:.2f} | ${receipt.downturn_liquidation_price:.2f}")
    print(f"    Expected Distress Liquidation:${receipt.expected_distress_liquidation_price:.2f}")
    print(f"    Ex-Ante Risky Debt Capacity:  ${receipt.risky_debt_capacity:.2f} (Haircut: -{receipt.debt_capacity_haircut_pct:.2f}%)")
    print(f"    Fire-Sale Haircut / Loss:     {receipt.fire_sale_haircut_pct:.2f}% (${receipt.collateral_capacity_loss:.2f})")
    print("-" * 80)
    print(f"  Collateral Equilibrium Regime:  {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def dixit_hysteresis_command(args: argparse.Namespace) -> None:
    """CLI handler for Dixit (1989) Entry-Exit Hysteresis Band & Switching Engine."""
    import json
    from src.analytics.dixit_hysteresis_entry_exit import (
        calculate_dixit_hysteresis,
        persist_dixit_hysteresis_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    price = float(getattr(args, "price", 1.10) if getattr(args, "price", None) is not None else 1.10)
    cost = float(getattr(args, "cost", 1.00) if getattr(args, "cost", None) is not None else 1.00)
    entry_k = float(getattr(args, "entry_k", 2.00) if getattr(args, "entry_k", None) is not None else 2.00)
    exit_l = float(getattr(args, "exit_l", 1.50) if getattr(args, "exit_l", None) is not None else 1.50)
    vol = float(getattr(args, "vol", 0.25) if getattr(args, "vol", None) is not None else 0.25)
    state = str(getattr(args, "state", "ACTIVE") or "ACTIVE").strip().upper()

    try:
        receipt = calculate_dixit_hysteresis(
            current_price_p=price,
            operating_cost_c=cost,
            entry_cost_k=entry_k,
            exit_cost_l=exit_l,
            price_volatility_sigma=vol,
            current_state=state,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_dixit_hysteresis_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Dixit hysteresis evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Dixit (1989) Entry-Exit Hysteresis Band & Switching Engine")
    print("=" * 80)
    print(f"  Operator / Ticker:              {receipt.ticker} (State: {receipt.current_state} -> Action: {receipt.recommended_action})")
    print(f"  Price P / Op Cost C / Vol sig:  ${receipt.current_price_p:.4f} | ${receipt.operating_cost_c:.4f} | {receipt.price_volatility_sigma * 100:.2f}%")
    print(f"  Sunk Costs (Entry k / Exit l):  ${receipt.entry_cost_k:.2f} | ${receipt.exit_cost_l:.2f} (beta1={receipt.root_beta1:.3f}, alpha={receipt.root_alpha:.3f})")
    print("-" * 80)
    print("  Coupled Switching Boundaries & Real-Option Valuations:")
    print(f"    Entry Trigger P_H (Marsh):    ${receipt.entry_trigger_ph:.4f} (Marsh=${receipt.marshallian_entry_trigger:.4f})")
    print(f"    Exit Trigger P_L (Marsh):     ${receipt.exit_trigger_pl:.4f} (Marsh=${receipt.marshallian_exit_trigger:.4f})")
    print(f"    Hysteresis Band Width:        ${receipt.hysteresis_band_width:.4f} (Option Prem: +${receipt.option_hysteresis_premium:.4f})")
    print(f"    Idle V0(P) / Active V1(P):    ${receipt.idle_value_v0:.2f} | ${receipt.active_value_v1:.2f} (Res: {receipt.value_matching_residual:.2e})")
    print("-" * 80)
    print(f"  Hysteresis Switching Regime:    {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def holmstrom_tirole_1998_command(args: argparse.Namespace) -> None:
    """CLI handler for Holmstrom & Tirole (1998) Private & Public Supply of Liquidity Engine."""
    import json
    from src.analytics.holmstrom_tirole_public_liquidity import (
        calculate_public_liquidity_supply,
        persist_public_liquidity_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    equity_a = float(getattr(args, "equity", 20.0) if getattr(args, "equity", None) is not None else 20.0)
    rho0 = float(getattr(args, "rho0", 0.70) if getattr(args, "rho0", None) is not None else 0.70)
    rho1 = float(getattr(args, "rho1", 1.45) if getattr(args, "rho1", None) is not None else 1.45)
    shock = float(getattr(args, "shock", 0.90) if getattr(args, "shock", None) is not None else 0.90)
    theta = float(getattr(args, "theta", 0.35) if getattr(args, "theta", None) is not None else 0.35)
    lam = float(getattr(args, "lambda_agg", 0.60) if getattr(args, "lambda_agg", None) is not None else 0.60)

    try:
        receipt = calculate_public_liquidity_supply(
            entrepreneur_equity_a=equity_a,
            pledgeable_return_rho0=rho0,
            total_return_rho1=rho1,
            interim_shock_rho=shock,
            shock_prob_theta=theta,
            aggregate_corr_lambda=lam,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_public_liquidity_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Public liquidity evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Holmstrom & Tirole (1998) Private & Public Supply of Liquidity Engine")
    print("=" * 80)
    print(f"  Sector / Ticker:                {receipt.ticker} (Net Worth A=${receipt.entrepreneur_equity_a:.2f}, Cont Efficient: {receipt.continuation_efficient})")
    print(f"  Pledgeable rho0 / Return rho1:  {receipt.pledgeable_return_rho0:.2f} | {receipt.total_return_rho1:.2f} (Interim Shock={receipt.interim_shock_rho:.2f}, Gap={receipt.pledgeable_liquidity_gap:.2f})")
    print(f"  Shock Prob theta / Agg lambda:  {receipt.shock_prob_theta * 100:.1f}% | {receipt.aggregate_corr_lambda * 100:.1f}% (Res Req={receipt.optimal_reserve_ratio_pct:.1f}%)")
    print("-" * 80)
    print("  Investment Capacity & Contingent Treasury Liquidity Equilibrium:")
    print(f"    Pooled / Agg / Hoard Scale:   ${receipt.pooled_investment_scale:.2f} | ${receipt.aggregate_investment_scale:.2f} | ${receipt.hoarding_investment_scale:.2f}")
    print(f"    Public Liquidity Scale Gain:  +${receipt.public_liquidity_scale_gain:.2f} (Social Welfare Gain: +${receipt.welfare_gain_public_supply:.2f})")
    print(f"    Treasury Liquidity q_L:       {receipt.treasury_liquidity_price_ql:.4f} (+{receipt.liquidity_shortage_premium_bps:.2f} bps liquidity premium)")
    print("-" * 80)
    print(f"  Liquidity Supply Regime:        {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def cppi_insurance_command(args: argparse.Namespace) -> None:
    """CLI handler for Black & Jones (1987) CPPI & TIPP Portfolio Insurance Engine."""
    import json
    from src.analytics.cppi_portfolio_insurance import (
        calculate_cppi_allocation,
        persist_cppi_insurance_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    wealth = float(getattr(args, "wealth", 100.0) if getattr(args, "wealth", None) is not None else 100.0)
    floor_v = float(getattr(args, "floor", 85.0) if getattr(args, "floor", None) is not None else 85.0)
    mult = float(getattr(args, "multiplier", 4.0) if getattr(args, "multiplier", None) is not None else 4.0)
    lev_cap = float(getattr(args, "max_lev", 1.0) if getattr(args, "max_lev", None) is not None else 1.0)
    strat = str(getattr(args, "strategy", "CPPI") or "CPPI").strip().upper()

    try:
        receipt = calculate_cppi_allocation(
            portfolio_value_w=wealth,
            floor_value_f=floor_v,
            multiplier_m=mult,
            max_leverage_cap=lev_cap,
            strategy=strat,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_cppi_insurance_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: CPPI portfolio insurance evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Black & Jones (1987) CPPI & TIPP Portfolio Insurance Engine")
    print("=" * 80)
    print(f"  Portfolio / Ticker:             {receipt.ticker} ({receipt.strategy})")
    print(f"  Wealth W / Floor F / Cushion C: ${receipt.portfolio_value_w:.2f} | ${receipt.floor_value_f:.2f} | ${receipt.cushion_c:.2f}")
    print(f"  Multiplier m / Lev Cap / Tol:   {receipt.multiplier_m:.2f}x | {receipt.max_leverage_cap:.2f}x | -{receipt.gap_crash_tolerance_pct:.2f}% max 1-step crash")
    print("-" * 80)
    print("  Dynamic Cushion Risk Allocation:")
    print(f"    Risky Asset Exposure E_t:     ${receipt.risky_exposure_e:.2f} ({receipt.risky_weight_pct:.2f}% weight)")
    print(f"    Safe Treasury Reserve B_t:    ${receipt.safe_cash_reserve_b:.2f} ({100.0 - receipt.risky_weight_pct:.2f}% weight)")
    print(f"    Cash Locked / Gap Breach:     {receipt.cash_locked} | {receipt.gap_risk_breach}")
    print("-" * 80)
    print(f"  Insurance Protection Regime:    {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def harris_raviv_debt_command(args: argparse.Namespace) -> None:
    """CLI handler for Harris & Raviv (1990) Capital Structure & Informational Debt Engine."""
    import json
    from src.analytics.harris_raviv_informational_debt import (
        calculate_harris_raviv_debt,
        persist_harris_raviv_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    y_min = float(getattr(args, "y_min", 40.0) if getattr(args, "y_min", None) is not None else 40.0)
    y_max = float(getattr(args, "y_max", 160.0) if getattr(args, "y_max", None) is not None else 160.0)
    liq_val = float(getattr(args, "liq_val", 95.0) if getattr(args, "liq_val", None) is not None else 95.0)
    audit_k = float(getattr(args, "audit_cost", 8.0) if getattr(args, "audit_cost", None) is not None else 8.0)
    debt_d = getattr(args, "debt", None)

    try:
        receipt = calculate_harris_raviv_debt(
            y_min=y_min,
            y_max=y_max,
            liquidation_value_l=liq_val,
            investigation_cost_k=audit_k,
            promised_debt_d=float(debt_d) if debt_d is not None else None,
            ticker=ticker,
        )
        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_harris_raviv_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Harris & Raviv evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Harris & Raviv (1990) Capital Structure & Informational Debt Engine")
    print("=" * 80)
    print(f"  Corporation / Ticker:           {receipt.ticker} (Cash-Flow Support: [${receipt.y_min:.2f}, ${receipt.y_max:.2f}])")
    print(f"  Liquidation L / Audit Cost k:   ${receipt.liquidation_value_l:.2f} | ${receipt.investigation_cost_k:.2f}")
    print(f"  Promised Debt D (Chosen):       ${receipt.promised_debt_d:.2f} (Default Audit Prob: {receipt.default_audit_prob * 100:.1f}%, Liq Prob: {receipt.liquidation_prob * 100:.1f}%)")
    print("-" * 80)
    print("  Informational Investigation & Liquidation Discipline Equilibrium:")
    print(f"    Optimal Debt Face D*:         ${receipt.optimal_debt_d_star:.2f} (Max Firm Value: ${receipt.optimal_firm_value_v_star:.2f})")
    print(f"    Unlevered vs. V(D):           ${receipt.unlevered_value:.2f} -> ${receipt.firm_value_v_d:.2f} (Net Gain: +${receipt.net_discipline_value:.2f})")
    print(f"    Gross Liq / Expected Audit:   +${receipt.gross_liquidation_gain:.2f} | -${receipt.expected_investigation_cost:.2f} (Over-Lev Waste: ${receipt.over_leverage_waste:.2f})")
    print("-" * 80)
    print(f"  Debt Discipline Regime:         {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
