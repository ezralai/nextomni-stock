"""Systemic risk, intermediary asset pricing, and microstructure equilibrium CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def intermediary_command(args: argparse.Namespace) -> None:
    """CLI handler for He-Kelly-Manela (2017) Intermediary Asset Pricing Engine."""
    import json
    from src.analytics.intermediary_asset_pricing import (
        evaluate_intermediary_pricing_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    eta = getattr(args, "dealer_capital_ratio", None)
    if eta is not None:
        eta = float(eta)
    eta0 = getattr(args, "baseline_capital_ratio", None)
    if eta0 is not None:
        eta0 = float(eta0)
    lev = getattr(args, "dealer_leverage", None)
    if lev is not None:
        lev = float(lev)
    lev0 = getattr(args, "baseline_leverage", None)
    if lev0 is not None:
        lev0 = float(lev0)
    beta = getattr(args, "capital_beta", None)
    if beta is not None:
        beta = float(beta)

    try:
        receipt = evaluate_intermediary_pricing_profile(
            ticker=ticker,
            dealer_capital_ratio=eta,
            baseline_capital_ratio=eta0,
            dealer_leverage_ratio=lev,
            baseline_leverage_ratio=lev0,
            intermediary_capital_beta=beta,
        )
    except Exception as ex:
        print(f"\nError: Intermediary Asset Pricing evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (HIGH INTERMEDIARY RISK CAPITAL LEADER)" if receipt.is_high_intermediary_risk_leader else "NO"
    haven_str = "YES (INTERMEDIARY DISTRESS SAFE HAVEN)" if receipt.is_intermediary_distress_safe_haven else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: He-Kelly-Manela (2017) Intermediary Pricing Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Primary Dealer Balance Sheet & Capital Inputs:")
    print(f"    Dealer Capital Ratio (eta_t):   {receipt.dealer_capital_ratio:>10.2%}")
    print(f"    Baseline Capital (eta_0):       {receipt.baseline_capital_ratio:>10.2%}")
    print(f"    Capital Shock ((eta-eta0)/eta0):{receipt.capital_ratio_shock_pct:>+10.2%}")
    print(f"    Dealer Leverage (Assets/Equity):{receipt.dealer_leverage_ratio:>10.2f}x")
    print(f"    Baseline Leverage (Lev_0):      {receipt.baseline_leverage_ratio:>10.2f}x")
    print(f"    Intermediary Capital Beta:      {receipt.intermediary_capital_beta:>+10.2f}")
    print("-" * 80)
    print("  He-Kelly-Manela Intermediary Risk Inferences:")
    print(f"    Balance Sheet Capacity (C_dlr): {receipt.balance_sheet_capacity_index:>10.2f}")
    print(f"    Intermediary Risk Premium:      {receipt.intermediary_risk_premium_pct:>+10.2f}% / yr")
    print(f"    Pricing Impulse (IAPI_t):       {receipt.intermediary_pricing_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Intermediary Regime & Alpha Projections:")
    print(f"    Intermediary Pricing Regime:    {receipt.regime}")
    print(f"    High Intermediary Risk Leader:  {lead_str}")
    print(f"    Intermediary Safe Haven:        {haven_str}")
    print(f"    Expected Intermediary Alpha:    {receipt.expected_intermediary_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def margin_pricing_command(args: argparse.Namespace) -> None:
    """CLI handler for Gârleanu & Pedersen (2011) Margin-Based Asset Pricing Engine."""
    import json
    from src.analytics.margin_asset_pricing import (
        evaluate_margin_pricing_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    m_i = getattr(args, "margin_requirement", None)
    if m_i is not None:
        m_i = float(m_i)
    m_0 = getattr(args, "baseline_margin", None)
    if m_0 is not None:
        m_0 = float(m_0)
    psi = getattr(args, "shadow_cost", None)
    if psi is not None:
        psi = float(psi)
    beta = getattr(args, "market_beta", None)
    if beta is not None:
        beta = float(beta)
    mrp = getattr(args, "market_risk_premium", None)
    if mrp is not None:
        mrp = float(mrp)
    rf = getattr(args, "risk_free_rate", None)
    if rf is not None:
        rf = float(rf)

    try:
        receipt = evaluate_margin_pricing_profile(
            ticker=ticker,
            margin_requirement=m_i,
            baseline_margin_requirement=m_0,
            margin_shadow_cost_psi=psi,
            market_beta=beta,
            market_risk_premium_pct=mrp,
            risk_free_rate_pct=rf,
        )
    except Exception as ex:
        print(f"\nError: Margin Asset Pricing evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    disc_str = "YES (MARGIN CONSTRAINED BASIS DISCOUNT)" if receipt.is_margin_constrained_discount else "NO"
    trap_str = "YES (HIGH-BETA MARGIN OVERPRICING TRAP)" if receipt.is_margin_overpricing_trap else "NO"
    bab_str = "YES (BETTING AGAINST BETA ALPHA)" if receipt.is_bab_alpha_opportunity else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Gârleanu & Pedersen (2011) Margin-Based Asset Pricing Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Margin Requirements & Leverage Constraints:")
    print(f"    Margin Haircut (m_i):           {receipt.margin_requirement:>10.2%}")
    print(f"    Baseline Haircut (m_0):         {receipt.baseline_margin_requirement:>10.2%}")
    print(f"    Margin Shadow Cost (psi):       {receipt.margin_shadow_cost_psi:>10.2%}")
    print(f"    Systematic Market Beta (beta):  {receipt.market_beta:>10.2f}")
    print(f"    Market Risk Premium (lambda_m): {receipt.market_risk_premium_pct:>10.2f}%")
    print(f"    Risk-Free Rate (R_f):           {receipt.risk_free_rate_pct:>10.2f}%")
    print("-" * 80)
    print("  Margin-CAPM Expected Return & Basis Spread:")
    print(f"    Standard CAPM Return:           {receipt.standard_capm_expected_return_pct:>10.2f}% / yr")
    print(f"    Margin Premium (m_i * psi):     {receipt.margin_premium_contribution_pct:>+10.2f}% / yr")
    print(f"    Margin-CAPM Expected Return:    {receipt.margin_capm_expected_return_pct:>10.2f}% / yr")
    print(f"    Basis Spread Discount (D_i):    {receipt.basis_spread_discount_pct:>+10.2f}%")
    print(f"    BAB Compression Score:          {receipt.bab_leverage_compression_score:>+10.2f}")
    print(f"    Pricing Impulse:                {receipt.margin_pricing_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Margin Pricing Regime & Alpha Projections:")
    print(f"    Margin Pricing Regime:          {receipt.regime}")
    print(f"    Margin Constrained Discount:    {disc_str}")
    print(f"    High-Beta Overpricing Trap:     {trap_str}")
    print(f"    BAB Alpha Opportunity:          {bab_str}")
    print(f"    Expected Margin Alpha:          {receipt.expected_margin_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def ses_command(args: argparse.Namespace) -> None:
    """CLI handler for Acharya et al. (2017) Systemic Expected Shortfall Engine."""
    import json
    from src.analytics.systemic_expected_shortfall import (
        evaluate_ses_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    c_tail = getattr(args, "market_tail_threshold", None)
    if c_tail is not None:
        c_tail = float(c_tail)
    mes = getattr(args, "marginal_shortfall", None)
    if mes is not None:
        mes = float(mes)
    lev = getattr(args, "leverage", None)
    if lev is not None:
        lev = float(lev)
    lev0 = getattr(args, "baseline_leverage", None)
    if lev0 is not None:
        lev0 = float(lev0)

    try:
        receipt = evaluate_ses_profile(
            ticker=ticker,
            market_tail_threshold_pct=c_tail,
            marginal_expected_shortfall_pct=mes,
            institution_leverage=lev,
            baseline_leverage=lev0,
        )
    except Exception as ex:
        print(f"\nError: Systemic Expected Shortfall evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    crit_str = "YES (CRITICAL SYSTEMIC EXTERNALITY THREAT)" if receipt.is_critical_systemic_threat else "NO"
    def_str = "YES (DEFENSIVE SYSTEMIC RESILIENCE)" if receipt.is_defensive_systemic_resilience else "NO"
    elev_str = "YES (ELEVATED MARGINAL TAIL SENSITIVITY)" if receipt.is_elevated_tail_sensitivity else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Acharya et al. (2017) Systemic Expected Shortfall (SES) Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Systemic Tail Conditioning & Leverage Inputs:")
    print(f"    Crisis Conditioning Drop (C):   {receipt.market_tail_threshold_pct:>10.2f}%")
    print(f"    Marginal Expected Shortfall:    {receipt.marginal_expected_shortfall_pct:>10.2f}% (MES_i)")
    print(f"    Institution Leverage:           {receipt.institution_leverage:>10.2f}x (Assets/Equity)")
    print(f"    Baseline Leverage:              {receipt.baseline_leverage:>10.2f}x")
    print(f"    Tail Dependence Ratio (MES/C):  {receipt.tail_dependence_ratio:>10.2f}x")
    print("-" * 80)
    print("  Acharya et al. Systemic Risk Inferences:")
    print(f"    Systemic Expected Shortfall:    {receipt.systemic_expected_shortfall_pct:>10.2f}% (SES_i)")
    print(f"    Pigouvian Capital Surcharge:    {receipt.systemic_capital_surcharge_pct:>10.2f}% (tau_i)")
    print(f"    Systemic Fragility Impulse:     {receipt.systemic_fragility_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Systemic Regime & Alpha Projections:")
    print(f"    Systemic Risk Regime:           {receipt.regime}")
    print(f"    Critical Systemic Threat:       {crit_str}")
    print(f"    Defensive Systemic Resilience:  {def_str}")
    print(f"    Elevated Tail Sensitivity:      {elev_str}")
    print(f"    Expected Systemic Alpha:        {receipt.expected_systemic_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def covar_command(args: argparse.Namespace) -> None:
    """CLI handler for Adrian & Brunnermeier (2016) CoVaR Tail Spillover Engine."""
    import json
    from src.analytics.covar_systemic_spillover import (
        evaluate_covar_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    q = getattr(args, "quantile", None)
    if q is not None:
        q = float(q)
    var_i = getattr(args, "standalone_var", None)
    if var_i is not None:
        var_i = float(var_i)
    var_m = getattr(args, "system_var", None)
    if var_m is not None:
        var_m = float(var_m)
    beta = getattr(args, "tail_beta", None)
    if beta is not None:
        beta = float(beta)

    try:
        receipt = evaluate_covar_profile(
            ticker=ticker,
            tail_quantile=q,
            standalone_var_pct=var_i,
            system_unconditional_var_pct=var_m,
            tail_beta=beta,
        )
    except Exception as ex:
        print(f"\nError: CoVaR Tail Spillover evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    crit_str = "YES (HIGH SYSTEMIC SPILLOVER CONTAGION)" if receipt.is_critical_spillover_threat else "NO"
    abs_str = "YES (SYSTEMIC DISTRESS ABSORBER)" if receipt.is_systemic_distress_absorber else "NO"
    elev_str = "YES (ELEVATED TAIL SPILLOVER)" if receipt.is_elevated_spillover else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Adrian & Brunnermeier (2016) CoVaR Spillover Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Tail & Quantile Conditioning Inputs:")
    print(f"    Tail Confidence Quantile (q):   {receipt.tail_quantile:>10.2%}")
    print(f"    Standalone Stock VaR (VaR_i):   {receipt.standalone_var_pct:>10.2f}%")
    print(f"    Unconditional Market VaR (VaR_m):{receipt.system_unconditional_var_pct:>10.2f}%")
    print(f"    Tail Quantile Regression Beta:  {receipt.tail_beta:>10.2f}")
    print("-" * 80)
    print("  Adrian-Brunnermeier CoVaR & Spillover Inferences:")
    print(f"    Conditional System CoVaR:       {receipt.conditional_system_covar_pct:>10.2f}% (CoVaR_{{m|i}})")
    print(f"    Marginal Contribution (ΔCoVaR): {receipt.delta_covar_pct:>10.2f}%")
    print(f"    Systemic Exposure (ΔCoVaR_{{i|m}}):{receipt.systemic_exposure_covar_pct:>10.2f}%")
    print(f"    Spillover Multiplier:           {receipt.systemic_spillover_multiplier:>10.2f}x (ΔCoVaR / VaR_m)")
    print(f"    Fragility Impulse:              {receipt.covar_fragility_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  CoVaR Regime & Alpha Projections:")
    print(f"    CoVaR Spillover Regime:         {receipt.regime}")
    print(f"    High Spillover Threat:          {crit_str}")
    print(f"    Systemic Distress Absorber:     {abs_str}")
    print(f"    Elevated Tail Spillover:        {elev_str}")
    print(f"    Expected CoVaR Alpha:           {receipt.expected_covar_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def amh_command(args: argparse.Namespace) -> None:
    """CLI handler for Andrew W. Lo (2004, 2005) Adaptive Markets Hypothesis Engine."""
    import json
    from src.analytics.adaptive_markets import (
        evaluate_amh_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    vr = getattr(args, "variance_ratio", None)
    if vr is not None:
        vr = float(vr)
    rho = getattr(args, "autocorrelation", None)
    if rho is not None:
        rho = float(rho)
    dd = getattr(args, "drawdown", None)
    if dd is not None:
        dd = float(dd)
    vol = getattr(args, "volatility", None)
    if vol is not None:
        vol = float(vol)
    vol0 = getattr(args, "baseline_volatility", None)
    if vol0 is not None:
        vol0 = float(vol0)

    try:
        receipt = evaluate_amh_profile(
            ticker=ticker,
            lo_mackinlay_variance_ratio=vr,
            serial_autocorrelation_rho1=rho,
            ecological_stress_drawdown=dd,
            realized_volatility=vol,
            baseline_volatility=vol0,
        )
    except Exception as ex:
        print(f"\nError: Adaptive Markets Hypothesis evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sat_str = "YES (HIGH COMPETITIVE SATURATION)" if receipt.is_competitive_saturation else "NO"
    punc_str = "YES (PUNCTUATED EQUILIBRIUM BEHAVIORAL REGIME)" if receipt.is_punctuated_equilibrium else "NO"
    rec_str = "YES (ADAPTIVE ARBITRAGE RECOVERY)" if receipt.is_adaptive_recovery else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Andrew W. Lo (2004, 2005) Adaptive Markets Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Evolutionary & Microstructure Dynamics:")
    print(f"    Variance Ratio (Lo-MacKinlay):  {receipt.lo_mackinlay_variance_ratio:>10.4f} (VR=1.0 under Random Walk)")
    print(f"    Serial Autocorrelation (rho_1): {receipt.serial_autocorrelation_rho1:>+10.4f}")
    print(f"    Ecological Stress Drawdown:     {receipt.ecological_stress_drawdown:>10.2%}")
    print(f"    Realized Volatility:            {receipt.realized_volatility:>10.2%}")
    print(f"    Baseline Volatility:            {receipt.baseline_volatility:>10.2%}")
    print("-" * 80)
    print("  Andrew W. Lo Adaptive Markets Metrics:")
    print(f"    Adaptive Efficiency Index:      {receipt.adaptive_market_efficiency_index:>10.4f} (E_AMH in [0..1])")
    print(f"    Arbitrage Carrying Capacity:    {receipt.arbitrage_carrying_capacity:>10.2f}x (K_arb)")
    print(f"    Adaptation Selection Pressure:  {receipt.evolutionary_adaptation_pressure:>+10.4f} (Pi_evol)")
    print(f"    Arbitrage Impulse:              {receipt.amh_arbitrage_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  AMH Regime & Alpha Projections:")
    print(f"    Adaptive Markets Regime:        {receipt.regime}")
    print(f"    Competitive Saturation:         {sat_str}")
    print(f"    Punctuated Equilibrium:         {punc_str}")
    print(f"    Adaptive Arbitrage Recovery:    {rec_str}")
    print(f"    Expected Adaptive Alpha:        {receipt.expected_adaptive_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def search_bargaining_command(args: argparse.Namespace) -> None:
    """CLI handler for Duffie-Gârleanu-Pedersen (2005) OTC Search & Bargaining Engine."""
    import json
    from src.analytics.search_bargaining_illiquidity import (
        evaluate_search_bargaining_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    lam = getattr(args, "search_intensity", None)
    if lam is not None:
        lam = float(lam)
    q = getattr(args, "bargaining_power", None)
    if q is not None:
        q = float(q)
    chi = getattr(args, "inventory_cost", None)
    if chi is not None:
        chi = float(chi)
    r = getattr(args, "discount_rate", None)
    if r is not None:
        r = float(r)
    d = getattr(args, "cash_flow_rate", None)
    if d is not None:
        d = float(d)

    try:
        receipt = evaluate_search_bargaining_profile(
            ticker=ticker,
            search_intensity_lambda=lam,
            investor_bargaining_power=q,
            dealer_inventory_cost=chi,
            opportunity_cost_rate=r,
            asset_cash_flow_rate=d,
        )
    except Exception as ex:
        print(f"\nError: Search-and-Bargaining Illiquidity evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    frz_str = "YES (SEVERE OTC SEARCH FREEZE)" if receipt.is_severe_search_freeze else "NO"
    cen_str = "YES (HIGH-LIQUIDITY CENTRALIZED MATCHING)" if receipt.is_centralized_high_liquidity else "NO"
    elev_str = "YES (ELEVATED SEARCH FRICTION)" if receipt.is_elevated_search_friction else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Duffie-Gârleanu-Pedersen (2005) OTC Search & Bargaining Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Search & Bargaining Parameters:")
    print(f"    Search Arrival Intensity (λ):   {receipt.search_intensity_lambda:>10.2f} contacts / yr")
    print(f"    Investor Bargaining Power (q):  {receipt.investor_bargaining_power:>10.2%}")
    print(f"    Dealer Inventory Cost (χ):      {receipt.dealer_inventory_cost:>10.2%}")
    print(f"    Opportunity Discount Rate (r):  {receipt.opportunity_cost_rate:>10.2%}")
    print(f"    Cash Flow / Yield Rate (D):     {receipt.asset_cash_flow_rate:>10.2%}")
    print("-" * 80)
    print("  DGP Search Valuation & Spread Inferences:")
    print(f"    Search Illiquidity Discount:    {receipt.search_illiquidity_discount_pct:>10.2f}% (S_DGP)")
    print(f"    Endogenous Bid-Ask Spread:      {receipt.endogenous_bid_ask_spread_pct:>10.2f}% (ΔP)")
    print(f"    Frictionless Walrasian Price:  ${receipt.walrasian_frictionless_price:>10.2f} (P*)")
    print(f"    OTC Effective Market Price:    ${receipt.otc_effective_price:>10.2f} (P_OTC)")
    print(f"    Search Fragility Impulse:       {receipt.dgp_illiquidity_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Search Regime & Alpha Projections:")
    print(f"    Search-and-Bargaining Regime:   {receipt.regime}")
    print(f"    Severe Search Freeze:           {frz_str}")
    print(f"    Centralized Matching:           {cen_str}")
    print(f"    Elevated Search Friction:       {elev_str}")
    print(f"    Expected Search Alpha:          {receipt.expected_search_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def chs_distress_command(args: argparse.Namespace) -> None:
    """CLI handler for Campbell-Hilscher-Szilagyi (2008) Financial Distress Puzzle Engine."""
    import json
    from src.analytics.campbell_distress_puzzle import (
        evaluate_campbell_distress_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    nimta = getattr(args, "nimta", None)
    if nimta is not None:
        nimta = float(nimta)
    tlmta = getattr(args, "tlmta", None)
    if tlmta is not None:
        tlmta = float(tlmta)
    cashmta = getattr(args, "cashmta", None)
    if cashmta is not None:
        cashmta = float(cashmta)
    exret = getattr(args, "excess_return", None)
    if exret is not None:
        exret = float(exret)
    sigma = getattr(args, "sigma", None)
    if sigma is not None:
        sigma = float(sigma)
    rsize = getattr(args, "relative_size", None)
    if rsize is not None:
        rsize = float(rsize)
    mb = getattr(args, "market_to_book", None)
    if mb is not None:
        mb = float(mb)

    try:
        receipt = evaluate_campbell_distress_profile(
            ticker=ticker,
            net_income_to_market_assets=nimta,
            total_liabilities_to_market_assets=tlmta,
            cash_to_market_assets=cashmta,
            trailing_excess_return=exret,
            idiosyncratic_volatility_sigma=sigma,
            relative_firm_size=rsize,
            market_to_book_ratio=mb,
        )
    except Exception as ex:
        print(f"\nError: Campbell Distress evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    trap_str = "YES (DISTRESS ANOMALY OVERPRICED TRAP)" if receipt.is_distress_anomaly_trap else "NO"
    fort_str = "YES (SOLVENT FINANCIAL FORTRESS)" if receipt.is_solvent_financial_fortress else "NO"
    watch_str = "YES (ELEVATED DISTRESS WATCH)" if receipt.is_elevated_distress_watch else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Campbell-Hilscher-Szilagyi (2008) Distress Puzzle Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  CHS Accounting & Market Balance-Sheet Ratios:")
    print(f"    Net Income to Market Assets:    {receipt.net_income_to_market_assets:>10.2%} (NIMTA)")
    print(f"    Total Liabilities to Mkt Assets:{receipt.total_liabilities_to_market_assets:>10.2%} (TLMTA)")
    print(f"    Cash to Market Assets:          {receipt.cash_to_market_assets:>10.2%} (CASHMTA)")
    print(f"    Trailing Excess Return:         {receipt.trailing_excess_return:>+10.2%} (EXRET vs S&P 500)")
    print(f"    Idiosyncratic Volatility:       {receipt.idiosyncratic_volatility_sigma:>10.2%} (SIGMA)")
    print(f"    Relative Market Size (log):     {receipt.relative_firm_size:>10.2f} (RSIZE)")
    print(f"    Market-to-Book Ratio:           {receipt.market_to_book_ratio:>10.2f}x (MB)")
    print("-" * 80)
    print("  Campbell-Hilscher-Szilagyi Distress Inferences:")
    print(f"    CHS Logit Distress Score:      {receipt.chs_logit_score:>10.4f}")
    print(f"    12-Month Failure Probability:   {receipt.failure_probability_12m_pct:>10.4f}% (P(Failure))")
    print(f"    Distress Anomaly Alpha Drag:    {receipt.distress_anomaly_alpha_drag_pct:>+10.2f}% / year")
    print(f"    Fragility Impulse:              {receipt.chs_fragility_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Distress Regime & Alpha Projections:")
    print(f"    Solvency Distress Regime:       {receipt.regime}")
    print(f"    Distress Anomaly Trap:          {trap_str}")
    print(f"    Solvent Financial Fortress:     {fort_str}")
    print(f"    Elevated Distress Watch:        {watch_str}")
    print(f"    Expected Distress Alpha:        {receipt.expected_distress_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def grossman_stiglitz_command(args: argparse.Namespace) -> None:
    """CLI handler for Grossman & Stiglitz (1980) Informational Equilibrium Engine."""
    import json
    from src.analytics.grossman_stiglitz_equilibrium import (
        evaluate_grossman_stiglitz_profile,
        calculate_grossman_stiglitz_equilibrium,
        verify_grossman_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    cost = getattr(args, "cost", None)
    if cost is None:
        cost = 0.0020
    else:
        cost = float(cost)

    risk_aversion = getattr(args, "risk_aversion", None)
    if risk_aversion is None:
        risk_aversion = 2.50
    else:
        risk_aversion = float(risk_aversion)

    fund_var = getattr(args, "fundamental_var", None)
    if fund_var is not None:
        fund_var = float(fund_var)

    noise_var = getattr(args, "noise_var", None)
    if noise_var is not None:
        noise_var = float(noise_var)

    lam_override = getattr(args, "informed_fraction", None)
    if lam_override is not None:
        lam_override = float(lam_override)

    try:
        if fund_var is not None and noise_var is not None:
            receipt = calculate_grossman_stiglitz_equilibrium(
                ticker=ticker,
                latest_price=100.0,
                fundamental_variance=fund_var,
                signal_noise_variance=0.30 * fund_var,
                noise_trader_variance=noise_var,
                risk_aversion=risk_aversion,
                information_cost=cost,
                observed_lambda_override=lam_override,
            )
        else:
            receipt = evaluate_grossman_stiglitz_profile(
                ticker=ticker,
                risk_aversion=risk_aversion,
                information_cost=cost,
            )
    except Exception as ex:
        print(f"\nError: Grossman-Stiglitz evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    eff_str = "YES (COMPETITIVE SATURATION)" if receipt.is_efficient_saturated else "NO"
    opp_str = "YES (INFORMATIONAL RENT OPPORTUNITY)" if receipt.is_noisy_opportunity else "NO"
    herd_str = "YES (UNINFORMED HERD DOMINATED)" if receipt.is_uninformed_herd else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Grossman & Stiglitz (1980) Informational Equilibrium Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Price (P_t):             ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Microstructure & Information Parameters:")
    print(f"    Fundamental Variance (sigma_u^2):   {receipt.fundamental_variance:>10.6f}")
    print(f"    Signal Noise Var (sigma_eps^2):    {receipt.signal_noise_variance:>10.6f}")
    print(f"    Noise Trader Var (sigma_x^2):      {receipt.noise_trader_variance:>10.6f}")
    print(f"    Noise-to-Signal Ratio:             {receipt.noise_to_signal_ratio:>10.4f}")
    print(f"    Investor CARA Risk Aversion:       {receipt.risk_aversion:>10.2f}")
    print(f"    Info Acquisition Cost (c):         {receipt.information_cost * 10000.0:>10.1f} bps ({receipt.information_cost:.4%})")
    print("-" * 80)
    print("  Grossman-Stiglitz Equilibrium Inferences:")
    print(f"    Equilibrium Informed Fraction:     {receipt.equilibrium_informed_fraction:>10.2%} (Lambda*)")
    print(f"    Price Informativeness Index:       {receipt.price_informativeness:>10.2%} (I_GS)")
    print(f"    Uninformed Posterior Var (Var_P):  {receipt.uninformed_posterior_variance:>10.6f}")
    print(f"    Informed Posterior Var (Var_th):   {receipt.informed_posterior_variance:>10.6f}")
    print(f"    Gross Informational Value:         {receipt.gross_informational_value * 10000.0:>10.1f} bps/session")
    print(f"    Net Informational Alpha:           {receipt.net_informational_alpha * 10000.0:>+10.1f} bps/session")
    print("-" * 80)
    print("  Informational Regime & Alpha Projections:")
    print(f"    Informational Regime:              {receipt.informational_regime}")
    print(f"    Informationally Efficient:         {eff_str}")
    print(f"    Noisy Equilibrium Opportunity:     {opp_str}")
    print(f"    Uninformed Herd Dominated:         {herd_str}")
    print(f"    Expected Annual Alpha Boost:       {receipt.expected_alpha_boost_bps:>+10.1f} bps / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_grossman_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def information_risk_command(args: argparse.Namespace) -> None:
    """CLI handler for Easley, Hvidkjaer & O'Hara (2002, 2004) Information Risk Engine."""
    import json
    from src.analytics.information_risk_capital import (
        evaluate_information_risk_profile,
        calculate_information_risk_premium,
        verify_information_risk_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    pin = getattr(args, "pin", None)
    if pin is not None:
        pin = float(pin)

    beta = getattr(args, "beta", None)
    if beta is not None:
        beta = float(beta)

    rf = getattr(args, "rf", None)
    if rf is None:
        rf = 0.0425
    else:
        rf = float(rf)

    erp = getattr(args, "erp", None)
    if erp is None:
        erp = 0.0550
    else:
        erp = float(erp)

    lambda_info = getattr(args, "lambda_info", None)
    if lambda_info is None:
        lambda_info = 0.2500
    else:
        lambda_info = float(lambda_info)

    try:
        receipt = evaluate_information_risk_profile(
            ticker=ticker,
            pin_override=pin,
            market_beta_override=beta,
            risk_free_rate=rf,
            equity_risk_premium=erp,
            lambda_info=lambda_info,
        )
    except Exception as ex:
        print(f"\nError: Information Risk evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    severe_str = "YES (SEVERE ADVERSE SELECTION)" if receipt.is_severe_surcharge else "NO"
    elev_str = "YES (ELEVATED INFORMATION RISK)" if receipt.is_elevated_risk else "NO"
    benign_str = "YES (BENIGN TRANSPARENT LIQUIDITY)" if receipt.is_benign_transparent else "NO"
    disc_str = "YES (DISCLOSURE EFFICIENCY DISCOUNT)" if receipt.is_minimal_discount else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Easley-Hvidkjaer-O'Hara (2002, 2004) Information Risk Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Price (P_t):             ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Microstructure & Asset Pricing Parameters:")
    print(f"    Probability of Informed Trading:   {receipt.pin:>10.2%} (PIN)")
    print(f"    Baseline Market PIN Benchmark:     {receipt.baseline_market_pin:>10.2%} (PIN_bar)")
    print(f"    Market Equity Beta (CAPM):         {receipt.market_equity_beta:>10.2f}x")
    print(f"    Standardized Information Beta:     {receipt.info_risk_beta:>+10.2f} (Beta_INFO)")
    print(f"    Info Factor Risk Premium:          {receipt.lambda_info_factor_premium:>10.2%} (lambda_INFO)")
    print("-" * 80)
    print("  Easley-Hvidkjaer-O'Hara Cost of Capital Inferences:")
    print(f"    CAPM Required Return (r_CAPM):     {receipt.capm_required_return_pct:>10.2f}% / year")
    print(f"    Information Risk Surcharge:        {receipt.cost_of_capital_surcharge_pct:>+10.2f}% / year")
    print(f"    Information Risk Surcharge (bps):  {receipt.cost_of_capital_surcharge_bps:>+10.1f} bps / year")
    print(f"    Total Required Hurdle Rate:        {receipt.total_required_hurdle_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Information Risk Regime & Surcharge Flags:")
    print(f"    Information Risk Regime:           {receipt.regime}")
    print(f"    Severe Adverse Selection:          {severe_str}")
    print(f"    Elevated Information Risk:         {elev_str}")
    print(f"    Benign Transparent Liquidity:      {benign_str}")
    print(f"    Minimal Disclosure Discount:       {disc_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_information_risk_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def admati_pfleiderer_command(args: argparse.Namespace) -> None:
    """CLI handler for Admati & Pfleiderer (1988) Volume Clustering & Execution Timing Engine."""
    import json
    from src.analytics.admati_pfleiderer_clustering import (
        evaluate_admati_pfleiderer_profile,
        calculate_admati_pfleiderer_clustering,
        verify_admati_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    disc_ratio = getattr(args, "discretionary_ratio", None)
    if disc_ratio is not None:
        disc_ratio = float(disc_ratio)

    informed_count = getattr(args, "informed_count", None)
    if informed_count is None:
        informed_count = 3
    else:
        informed_count = int(informed_count)

    spread_bps = getattr(args, "spread_bps", None)
    if spread_bps is not None:
        spread_bps = float(spread_bps)

    try:
        if disc_ratio is not None and spread_bps is not None:
            receipt = calculate_admati_pfleiderer_clustering(
                ticker=ticker,
                discretionary_liquidity_ratio=disc_ratio,
                informed_trader_count=informed_count,
                baseline_spread_bps=spread_bps,
            )
        else:
            receipt = evaluate_admati_pfleiderer_profile(
                ticker=ticker,
                discretionary_ratio_override=disc_ratio,
            )
    except Exception as ex:
        print(f"\nError: Admati-Pfleiderer evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    conc_str = "YES (OPTIMAL HIGH-DEPTH EXECUTION)" if receipt.is_concentrated_cluster else "NO"
    bal_str = "YES (BALANCED CONTINUOUS LIQUIDITY)" if receipt.is_balanced_equilibrium else "NO"
    drought_str = "YES (AVOID MIDDAY EXECUTION DROUGHT)" if receipt.is_midday_drought else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Admati-Pfleiderer (1988) Volume Clustering Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Price (P_t):             ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Microstructure & Coordination Parameters:")
    print(f"    Discretionary Liquidity Ratio:     {receipt.discretionary_liquidity_ratio:>10.2%}")
    print(f"    Non-Discretionary Variance:        {receipt.non_discretionary_variance:>10.4f}")
    print(f"    Informed Trader Count (k):         {receipt.informed_trader_count:>10d}")
    print(f"    Admati-Pfleiderer Clumping Index:  {receipt.clumping_index:>10.2%} (C_AP)")
    print("-" * 80)
    print("  Concentrated Trading Equilibrium Inferences:")
    print(f"    Market Depth Multiplier:           {receipt.market_depth_multiplier:>10.2f}x (D_AP)")
    print(f"    Kyle Lambda Impact Reduction:      {receipt.kyle_lambda_reduction_pct:>10.2f}%")
    print(f"    Execution Slippage Savings:        {receipt.execution_slippage_discount_bps:>10.1f} bps")
    print(f"    Recommended Execution Window:      {receipt.recommended_execution_window}")
    print("-" * 80)
    print("  Intraday Liquidity Regime & Execution Flags:")
    print(f"    Intraday Liquidity Regime:         {receipt.regime}")
    print(f"    Concentrated Liquidity Cluster:    {conc_str}")
    print(f"    Balanced Continuous Liquidity:     {bal_str}")
    print(f"    Midday High-Slippage Drought:      {drought_str}")
    print(f"    Optimal Execution Strategy:        {receipt.optimal_execution_timing}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_admati_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
