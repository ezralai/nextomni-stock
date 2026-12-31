"""Crisis contagion, crash risk, and equilibrium asset pricing CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def noise_bands_command(args: argparse.Namespace) -> None:
    """CLI handler for Black (1986) Noise Valuation Bounds & Mean-Reversion Engine."""
    import json
    from src.analytics.noise_valuation_bands import (
        evaluate_noise_valuation_profile,
        calculate_noise_valuation_bands,
        verify_noise_valuation_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    fund_val = getattr(args, "fundamental_value", None)
    if fund_val is not None:
        fund_val = float(fund_val)

    noise_ratio = getattr(args, "noise_ratio", None)
    if noise_ratio is not None:
        noise_ratio = float(noise_ratio)

    kappa = getattr(args, "kappa", None)
    if kappa is None:
        kappa = 0.35
    else:
        kappa = float(kappa)

    try:
        if fund_val is not None and noise_ratio is not None:
            receipt = calculate_noise_valuation_bands(
                ticker=ticker,
                latest_price=fund_val * (1.0 + 0.15),  # representative test point
                fundamental_value=fund_val,
                noise_to_information_ratio=noise_ratio,
                mean_reversion_speed_kappa=kappa,
            )
        else:
            receipt = evaluate_noise_valuation_profile(
                ticker=ticker,
                fundamental_value_override=fund_val,
                noise_ratio_override=noise_ratio,
            )
    except Exception as ex:
        print(f"\nError: Noise Valuation evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    disloc_str = "YES (OUTSIDE FACTOR-OF-TWO ENVELOPE)" if receipt.is_extreme_dislocation else "NO"
    over_str = "YES (NOISE OVERVALUATION DRAG)" if receipt.is_overvalued else "NO"
    under_str = "YES (DEEP VALUE MEAN-REVERSION TAILWIND)" if receipt.is_undervalued else "NO"
    eq_str = "YES (WELL-ANCHORED WITHIN EQUILIBRIUM CORRIDOR)" if receipt.is_equilibrium_band else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Black (1986) Noise Valuation Bounds Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print(f"  Fundamental Value (P*):         ${receipt.fundamental_value:.2f}")
    print("-" * 80)
    print("  Black (1986) Factor-of-Two Efficiency Envelopes:")
    print(f"    Lower Factor-of-Two Bound:         ${receipt.lower_factor2_bound:>10.2f} (0.50x P*)")
    print(f"    Inner Lower Corridor:              ${receipt.inner_lower_bound:>10.2f} (0.80x P*)")
    print(f"    Inner Upper Corridor:              ${receipt.inner_upper_bound:>10.2f} (1.25x P*)")
    print(f"    Upper Factor-of-Two Bound:         ${receipt.upper_factor2_bound:>10.2f} (2.00x P*)")
    print(f"    Inside Factor-of-Two Envelope:     {'YES' if receipt.is_within_factor2_bounds else 'NO'}")
    print("-" * 80)
    print("  Noise Dynamics & Variance Decomposition:")
    print(f"    Pricing Deviation from P*:         {receipt.noise_deviation_pct:>+10.2f}%")
    print(f"    Noise-to-Information Ratio:        {receipt.noise_to_information_ratio:>10.4f} (Var_noise / Var_info)")
    print(f"    Information Share:                 {receipt.information_share_pct:>10.2f}%")
    print(f"    Annual Convergence Rate (kappa):   {receipt.mean_reversion_speed_kappa:>10.2%}")
    print(f"    Expected Mean-Reversion Alpha:     {receipt.expected_reversion_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print("  Valuation Regime & Mean-Reversion Inferences:")
    print(f"    Noise Valuation Regime:            {receipt.regime}")
    print(f"    Extreme Noise Dislocation:         {disloc_str}")
    print(f"    Noise-Driven Overvaluation:        {over_str}")
    print(f"    Noise-Driven Undervaluation:       {under_str}")
    print(f"    Equilibrium Corridor:              {eq_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_noise_valuation_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def bad_beta_command(args: argparse.Namespace) -> None:
    """CLI handler for Campbell & Vuolteenaho (2004) Two-Beta ("Bad Beta, Good Beta") Engine."""
    import json
    from src.analytics.bad_beta_good_beta import (
        evaluate_two_beta_profile,
        calculate_two_beta_decomposition,
        verify_two_beta_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta_cf = getattr(args, "beta_cf", None)
    if beta_cf is not None:
        beta_cf = float(beta_cf)

    beta_dr = getattr(args, "beta_dr", None)
    if beta_dr is not None:
        beta_dr = float(beta_dr)

    gamma = getattr(args, "gamma", None)
    if gamma is None:
        gamma = 6.0
    else:
        gamma = float(gamma)

    try:
        if beta_cf is not None and beta_dr is not None:
            receipt = calculate_two_beta_decomposition(
                ticker=ticker,
                cash_flow_bad_beta=beta_cf,
                discount_rate_good_beta=beta_dr,
                risk_aversion_gamma=gamma,
            )
        else:
            receipt = evaluate_two_beta_profile(
                ticker=ticker,
                cash_flow_beta_override=beta_cf,
                discount_rate_beta_override=beta_dr,
                risk_aversion_gamma=gamma,
            )
    except Exception as ex:
        print(f"\nError: Two-Beta evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    cf_str = "YES (HIGH PERMANENT CASH-FLOW RISK)" if receipt.is_cash_flow_vulnerable else "NO"
    dr_str = "YES (GROWTH PROFILE / DISCOUNT-RATE DOMINATED)" if receipt.is_discount_rate_growth else "NO"
    def_str = "YES (DEFENSIVE LOW-BETA RESILIENCE)" if receipt.is_defensive_insulated else "NO"
    bal_str = "YES (BALANCED INTERTEMPORAL RISK)" if receipt.is_balanced_exposure else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Campbell-Vuolteenaho (2004) Two-Beta Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Two-Beta Systematic Market Decomposition:")
    print(f"    Total Market Beta (beta_M):        {receipt.total_market_beta:>10.2f}x (beta_CF + beta_DR)")
    print(f"    Cash-Flow Beta ('Bad Beta'):       {receipt.cash_flow_bad_beta:>10.2f}x (beta_CF)")
    print(f"    Discount-Rate Beta ('Good Beta'):  {receipt.discount_rate_good_beta:>10.2f}x (beta_DR)")
    print(f"    Bad Beta Ratio (beta_CF / beta_M): {receipt.bad_beta_ratio:>10.2%}")
    print("-" * 80)
    print("  ICAPM Risk Prices & Cost of Capital Inferences:")
    print(f"    Relative Risk Aversion (gamma):    {receipt.relative_risk_aversion_gamma:>10.2f}")
    print(f"    Cash-Flow Risk Price (lambda_CF):  {receipt.cash_flow_risk_price_pct:>10.2f}% / unit beta")
    print(f"    Discount-Rate Price (lambda_DR):   {receipt.discount_rate_risk_price_pct:>10.2f}% / unit beta")
    print(f"    Standard CAPM Required Return:     {receipt.standard_capm_return_pct:>10.2f}% / year")
    print(f"    Two-Beta ICAPM Required Return:    {receipt.two_beta_icapm_return_pct:>10.2f}% / year")
    print(f"    Bad Beta Hurdle Surcharge:         {receipt.bad_beta_hurdle_surcharge_bps:>+10.1f} bps / year")
    print("-" * 80)
    print("  Two-Beta Risk Regime & Classification:")
    print(f"    Intertemporal Risk Regime:         {receipt.regime}")
    print(f"    Cash-Flow Vulnerable (Bad Beta):   {cf_str}")
    print(f"    Discount-Rate Growth (Good Beta):  {dr_str}")
    print(f"    Defensive Insulated:               {def_str}")
    print(f"    Balanced Intertemporal Exposure:   {bal_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_two_beta_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def merton_recognition_command(args: argparse.Namespace) -> None:
    """CLI handler for Merton (1987) Incomplete Information & Investor Recognition Engine."""
    import json
    from src.analytics.merton_incomplete_information import (
        evaluate_merton_incomplete_info_profile,
        calculate_merton_incomplete_information,
        verify_merton_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    q_val = getattr(args, "recognition_q", None)
    if q_val is not None:
        q_val = float(q_val)

    lam_val = getattr(args, "shadow_lambda", None)
    if lam_val is not None:
        lam_val = float(lam_val)

    try:
        if q_val is not None and lam_val is not None:
            receipt = calculate_merton_incomplete_information(
                ticker=ticker,
                investor_recognition_ratio_q=q_val,
                shadow_cost_lambda=lam_val,
            )
        else:
            receipt = evaluate_merton_incomplete_info_profile(
                ticker=ticker,
                recognition_q_override=q_val,
                shadow_lambda_override=lam_val,
            )
    except Exception as ex:
        print(f"\nError: Merton Incomplete Information evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    negl_str = "YES (NEGLECTED FIRM HIGH SURCHARGE)" if receipt.is_neglected_firm else "NO"
    elev_str = "YES (ELEVATED INCOMPLETE INFORMATION)" if receipt.is_elevated_incomplete else "NO"
    broad_str = "YES (BROAD RECOGNITION EQUILIBRIUM)" if receipt.is_broad_recognition else "NO"
    univ_str = "YES (UNIVERSAL SATURATED COVERAGE)" if receipt.is_universal_saturated else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Merton (1987) Incomplete Information Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Investor Recognition & Idiosyncratic Risk:")
    print(f"    Investor Recognition Ratio (q):    {receipt.investor_recognition_ratio_q:>10.2%}")
    print(f"    Idiosyncratic Variance:            {receipt.idiosyncratic_variance:>10.6f} (sigma_eps^2)")
    print(f"    Market Equity Beta (beta_M):       {receipt.market_equity_beta:>10.2f}x")
    print(f"    Shadow Cost Multiplier (lambda):   {receipt.shadow_cost_lambda:>10.2f}")
    print("-" * 80)
    print("  Merton (1987) Cost of Capital & Surcharge Inferences:")
    print(f"    CAPM Required Return:              {receipt.capm_required_return_pct:>10.2f}% / year")
    print(f"    Merton Shadow Surcharge:           {receipt.merton_shadow_surcharge_pct:>+10.2f}% / year")
    print(f"    Merton Shadow Surcharge (bps):     {receipt.merton_shadow_surcharge_bps:>+10.1f} bps / year")
    print(f"    Total Required Hurdle Return:      {receipt.total_required_hurdle_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Recognition Regime & Neglected Firm Classification:")
    print(f"    Incomplete Information Regime:     {receipt.regime}")
    print(f"    Neglected Firm High Surcharge:     {negl_str}")
    print(f"    Elevated Incomplete Information:   {elev_str}")
    print(f"    Broad Recognition Equilibrium:     {broad_str}")
    print(f"    Universal Saturated Coverage:      {univ_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_merton_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def rare_disasters_command(args: argparse.Namespace) -> None:
    """CLI handler for Xavier Gabaix (2012) Variable Rare Disasters & Macro Tail Risk Engine."""
    import json
    from src.analytics.variable_rare_disasters import (
        evaluate_rare_disasters_profile,
        calculate_variable_rare_disasters,
        verify_disaster_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    lam_val = getattr(args, "disaster_lambda", None)
    if lam_val is not None:
        lam_val = float(lam_val)

    rec_val = getattr(args, "recovery_f", None)
    if rec_val is not None:
        rec_val = float(rec_val)

    gamma_val = getattr(args, "gamma", None)
    if gamma_val is not None:
        gamma_val = float(gamma_val)

    try:
        if lam_val is not None and rec_val is not None:
            kwargs = {
                "ticker": ticker,
                "disaster_arrival_rate_lambda": lam_val,
                "firm_dividend_recovery_factor_f": rec_val,
            }
            if gamma_val is not None:
                kwargs["risk_aversion_gamma"] = gamma_val
            receipt = calculate_variable_rare_disasters(**kwargs)
        else:
            receipt = evaluate_rare_disasters_profile(
                ticker=ticker,
                disaster_lambda_override=lam_val,
                recovery_f_override=rec_val,
            )
    except Exception as ex:
        print(f"\nError: Variable Rare Disasters evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    vuln_str = "YES (DISASTER VULNERABLE HIGH PREMIUM)" if receipt.is_disaster_vulnerable else "NO"
    cycl_str = "YES (CYCLICAL TAIL RISK EXPOSURE)" if receipt.is_cyclical_exposure else "NO"
    stab_str = "YES (BENIGN TAIL STABILITY)" if receipt.is_benign_stability else "NO"
    fort_str = "YES (DISASTER RESILIENT FORTRESS)" if receipt.is_resilient_fortress else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Gabaix (2012) Variable Rare Disasters Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Macro Disasters & Tail Resilience Parameters:")
    print(f"    Disaster Arrival Rate (lambda):    {receipt.disaster_arrival_rate_lambda:>10.2%} / year")
    print(f"    Consumption Contraction (B):       {receipt.consumption_factor_b:>10.2%}")
    print(f"    Pricing Kernel Spike (B^-gamma):   {receipt.pricing_kernel_disaster_spike:>10.2f}x")
    print(f"    Firm Recovery Factor (F):          {receipt.firm_dividend_recovery_factor_f:>10.2%}")
    print("-" * 80)
    print("  Gabaix (2012) Disaster Resilience & Hurdle Inferences:")
    print(f"    CAPM Required Return:              {receipt.capm_required_return_pct:>10.2f}% / year")
    print(f"    Disaster Resilience Premium (H):   {receipt.disaster_resilience_premium_pct:>+10.2f}% / year")
    print(f"    Disaster Resilience Premium (bps): {receipt.disaster_resilience_premium_bps:>+10.1f} bps / year")
    print(f"    Total Disaster Hurdle Return:      {receipt.total_disaster_hurdle_pct:>10.2f}% / year")
    print(f"    Implied Price/Dividend Multiple:   {receipt.implied_price_dividend_multiple:>10.2f}x")
    print("-" * 80)
    print("  Disaster Resilience Regime Classification:")
    print(f"    Macro Tail Regime:                 {receipt.regime}")
    print(f"    Disaster Vulnerable High Premium:  {vuln_str}")
    print(f"    Cyclical Tail Risk Exposure:       {cycl_str}")
    print(f"    Benign Tail Stability:             {stab_str}")
    print(f"    Disaster Resilient Fortress:       {fort_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_disaster_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def kyle_xiong_command(args: argparse.Namespace) -> None:
    """CLI handler for Albert S. Kyle & Wei Xiong (2001) Contagion as a Wealth Effect Engine."""
    import json
    from src.analytics.kyle_xiong_contagion import (
        evaluate_kyle_xiong_profile,
        calculate_kyle_xiong_contagion,
        verify_kyle_xiong_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    wealth_dd = getattr(args, "wealth_drawdown", None)
    if wealth_dd is not None:
        wealth_dd = float(wealth_dd)

    gamma_val = getattr(args, "gamma", None)
    if gamma_val is not None:
        gamma_val = float(gamma_val)

    vol_val = getattr(args, "volatility", None)
    if vol_val is not None:
        vol_val = float(vol_val)

    try:
        if wealth_dd is not None and vol_val is not None:
            kwargs = {
                "ticker": ticker,
                "arbitrageur_wealth_ratio": max(0.05, 1.0 - (wealth_dd / 100.0)),
                "fundamental_volatility": vol_val,
            }
            if gamma_val is not None:
                kwargs["risk_aversion_gamma"] = gamma_val
            receipt = calculate_kyle_xiong_contagion(**kwargs)
        else:
            receipt = evaluate_kyle_xiong_profile(
                ticker=ticker,
                wealth_drawdown_override=wealth_dd,
                gamma_override=gamma_val,
            )
    except Exception as ex:
        print(f"\nError: Kyle-Xiong Contagion evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    sys_str = "YES (SYSTEMIC LIQUIDATION CONTAGION)" if receipt.is_systemic_contagion else "NO"
    mod_str = "YES (MODERATE WEALTH SPILLOVER)" if receipt.is_moderate_spillover else "NO"
    ben_str = "YES (BENIGN DECOUPLED)" if receipt.is_benign_decoupled else "NO"
    sur_str = "YES (ARBITRAGE CAPITAL SURPLUS)" if receipt.is_capital_surplus else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Kyle & Xiong (2001) Wealth Contagion Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Arbitrageur Wealth & Capital Capacity Parameters:")
    print(f"    Arbitrageur Wealth Ratio:          {receipt.arbitrageur_wealth_ratio:>10.2f}x (W_t / W_0)")
    print(f"    Arbitrageur Wealth Drawdown:       {receipt.wealth_drawdown_pct:>10.2f}%")
    print(f"    Risk-Bearing Capacity (kappa):     {receipt.risk_bearing_capacity:>10.2f}")
    print("-" * 80)
    print("  Kyle & Xiong (2001) Spillover & Forced Liquidation Inferences:")
    print(f"    Contagion Spillover Beta:          {receipt.contagion_spillover_beta:>10.2f}x")
    print(f"    Non-Fundamental Excess Corr:       {receipt.non_fundamental_excess_corr:>10.2f} (Delta rho)")
    print(f"    Forced Liquidation Pressure:       {receipt.forced_liquidation_pressure:>10.1f} / 100")
    print(f"    Fire-Sale Liquidation Discount:    {receipt.liquidation_discount_pct:>10.2f}%")
    print(f"    Volatility Amplification Factor:   {receipt.volatility_amplification_factor:>10.2f}x")
    print("-" * 80)
    print("  Contagion Regime Classification:")
    print(f"    Market Contagion Regime:           {receipt.regime}")
    print(f"    Systemic Liquidation Contagion:    {sys_str}")
    print(f"    Moderate Wealth Spillover:         {mod_str}")
    print(f"    Benign Decoupled:                  {ben_str}")
    print(f"    Arbitrage Capital Surplus:         {sur_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_kyle_xiong_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def predatory_trading_command(args: argparse.Namespace) -> None:
    """CLI handler for Markus K. Brunnermeier & Lasse Heje Pedersen (2005) Predatory Trading Engine."""
    import json
    from src.analytics.predatory_trading import (
        evaluate_predatory_trading_profile,
        calculate_predatory_trading,
        verify_predatory_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    dist_size = getattr(args, "distressed_size", None)
    if dist_size is not None:
        dist_size = float(dist_size)

    pred_ratio = getattr(args, "predator_concentration", None)
    if pred_ratio is not None:
        pred_ratio = float(pred_ratio)

    depth_val = getattr(args, "market_depth", None)
    if depth_val is not None:
        depth_val = float(depth_val)

    try:
        if dist_size is not None and pred_ratio is not None:
            kwargs = {
                "ticker": ticker,
                "distressed_liquidation_size_pct_adv": dist_size,
                "predator_concentration_ratio": pred_ratio,
            }
            if depth_val is not None:
                kwargs["market_depth_multiplier"] = depth_val
            receipt = calculate_predatory_trading(**kwargs)
        else:
            receipt = evaluate_predatory_trading_profile(
                ticker=ticker,
                distressed_size_override=dist_size,
                predator_ratio_override=pred_ratio,
            )
    except Exception as ex:
        print(f"\nError: Predatory Trading evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    agg_str = "YES (AGGRESSIVE PREDATORY RUN)" if receipt.is_aggressive_predatory_run else "NO"
    coord_str = "YES (COORDINATED FRONT RUNNING)" if receipt.is_coordinated_front_running else "NO"
    comp_str = "YES (COMPETITIVE ABSORPTION)" if receipt.is_competitive_absorption else "NO"
    ben_str = "YES (BENIGN LIQUIDITY PROVISION)" if receipt.is_benign_liquidity else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Brunnermeier & Pedersen (2005) Predatory Trading Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Distressed Liquidation & Predator Order Flow Parameters:")
    print(f"    Distressed Liquidation Size:       {receipt.distressed_liquidation_size_pct_adv:>10.2f}% of ADV")
    print(f"    Predator Concentration Share:      {receipt.predator_concentration_ratio:>10.2%}")
    print(f"    Market Depth Multiplier:           {receipt.market_depth_multiplier:>10.2f}x")
    print(f"    Predatory Shorting Volume:         {receipt.predatory_shorting_volume_pct_adv:>10.2f}% of ADV")
    print("-" * 80)
    print("  Brunnermeier & Pedersen (2005) Price Overshoot & Slippage Inferences:")
    print(f"    Predatory Price Overshoot Ratio:   {receipt.price_overshoot_ratio:>10.2f}x")
    print(f"    Predatory Liquidity Drain Rate:    {receipt.predatory_liquidity_drain_pct:>10.2f}%")
    print(f"    Distressed Slippage Inflation:     {receipt.distressed_slippage_inflation_pct:>+10.2f}%")
    print(f"    Expected Post-Trough Rebound:      {receipt.expected_rebound_potential_pct:>10.2f}%")
    print("-" * 80)
    print("  Predatory Trading Regime Classification:")
    print(f"    Microstructure Regime:             {receipt.regime}")
    print(f"    Aggressive Predatory Run:          {agg_str}")
    print(f"    Coordinated Front-Running:         {coord_str}")
    print(f"    Competitive Absorption:            {comp_str}")
    print(f"    Benign Liquidity Provision:        {ben_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_predatory_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def hong_stein_crash_command(args: argparse.Namespace) -> None:
    """CLI handler for Harrison Hong & Jeremy C. Stein (2003) Crash Asymmetry & Overhang Engine."""
    import json
    from src.analytics.hong_stein_crash import (
        evaluate_hong_stein_crash_profile,
        calculate_hong_stein_crash,
        verify_hong_stein_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    disp_val = getattr(args, "opinion_dispersion", None)
    if disp_val is not None:
        disp_val = float(disp_val)

    const_val = getattr(args, "short_constraint", None)
    if const_val is not None:
        const_val = float(const_val)

    turn_val = getattr(args, "turnover", None)
    if turn_val is not None:
        turn_val = float(turn_val)

    try:
        if disp_val is not None and const_val is not None:
            kwargs = {
                "ticker": ticker,
                "opinion_dispersion_ratio": disp_val,
                "short_sale_constraint_tightness": const_val,
            }
            if turn_val is not None:
                kwargs["turnover_ratio"] = turn_val
            receipt = calculate_hong_stein_crash(**kwargs)
        else:
            receipt = evaluate_hong_stein_crash_profile(
                ticker=ticker,
                opinion_dispersion_override=disp_val,
                short_constraint_override=const_val,
            )
    except Exception as ex:
        print(f"\nError: Hong-Stein Crash evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    acute_str = "YES (ACUTE CRASH VULNERABILITY)" if receipt.is_acute_crash_vulnerability else "NO"
    elev_str = "YES (ELEVATED LATENT OVERHANG)" if receipt.is_elevated_latent_overhang else "NO"
    symm_str = "YES (SYMMETRIC UNCONSTRAINED)" if receipt.is_symmetric_unconstrained else "NO"
    cons_str = "YES (CONSENSUS STABILITY)" if receipt.is_consensus_stability else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hong & Stein (2003) Crash Asymmetry Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Differences of Opinion & Short-Sale Constraint Parameters:")
    print(f"    Opinion Dispersion Ratio:          {receipt.opinion_dispersion_ratio:>10.2%}")
    print(f"    Short-Sale Constraint Friction:    {receipt.short_sale_constraint_tightness:>10.2%}")
    print(f"    Trading Turnover Multiplier:       {receipt.turnover_ratio:>10.2f}x")
    print("-" * 80)
    print("  Hong & Stein (2003) Latent Overhang & Crash Asymmetry Inferences:")
    print(f"    Latent Information Overhang:       {receipt.latent_information_overhang:>10.2f} (I_latent)")
    print(f"    Conditional Crash Skewness:        {receipt.conditional_crash_skewness:>10.2f} (S_crash)")
    print(f"    Crash Vulnerability Index:         {receipt.crash_vulnerability_index:>10.1f} / 100")
    print(f"    Downside Volatility Surcharge:     {receipt.downside_volatility_surcharge_pct:>+10.2f}%")
    print(f"    Expected Cascade Drawdown:         {receipt.expected_crash_drawdown_pct:>10.2f}%")
    print("-" * 80)
    print("  Crash Vulnerability Regime Classification:")
    print(f"    Market Asymmetry Regime:           {receipt.regime}")
    print(f"    Acute Crash Vulnerability:         {acute_str}")
    print(f"    Elevated Latent Overhang:          {elev_str}")
    print(f"    Symmetric Unconstrained:           {symm_str}")
    print(f"    Consensus Stability:               {cons_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_hong_stein_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def breeden_ccapm_command(args: argparse.Namespace) -> None:
    """CLI handler for Douglas T. Breeden (1979) Consumption CAPM Engine."""
    import json
    from src.analytics.breeden_ccapm import (
        evaluate_breeden_ccapm_profile,
        calculate_breeden_ccapm,
        verify_breeden_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta_c = getattr(args, "consumption_beta", None)
    if beta_c is not None:
        beta_c = float(beta_c)

    lambda_c = getattr(args, "consumption_premium", None)
    if lambda_c is not None:
        lambda_c = float(lambda_c)

    c_vol = getattr(args, "consumption_vol", None)
    if c_vol is not None:
        c_vol = float(c_vol)

    try:
        if beta_c is not None and lambda_c is not None:
            kwargs = {
                "ticker": ticker,
                "consumption_beta": beta_c,
                "consumption_risk_premium": lambda_c,
            }
            if c_vol is not None:
                kwargs["consumption_growth_std"] = c_vol
            receipt = calculate_breeden_ccapm(**kwargs)
        else:
            receipt = evaluate_breeden_ccapm_profile(
                ticker=ticker,
                consumption_beta_override=beta_c,
                lambda_c_override=lambda_c,
            )
    except Exception as ex:
        print(f"\nError: Breeden CCAPM evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    high_str = "YES (HIGH CONSUMPTION EXPOSURE)" if receipt.is_high_consumption_exposure else "NO"
    mod_str = "YES (MODERATE PROCYCLICAL)" if receipt.is_moderate_procyclical else "NO"
    def_str = "YES (DEFENSIVE CONSUMPTION HEDGE)" if receipt.is_defensive_hedge else "NO"
    count_str = "YES (COUNTERCYCLICAL ASSET)" if receipt.is_countercyclical_asset else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Breeden (1979) Consumption CAPM Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Intertemporal Macro Consumption Parameters:")
    print(f"    Consumption Beta (beta_C):         {receipt.consumption_beta:>10.2f}x")
    print(f"    Consumption Correlation:           {receipt.consumption_correlation:>10.2f}")
    print(f"    Consumption Growth Volatility:     {receipt.consumption_growth_volatility_pct:>10.2f}% / year")
    print(f"    Unit Price of Consumption Risk:    {receipt.consumption_risk_premium_pct:>10.2f}% (lambda_C)")
    print("-" * 80)
    print("  Breeden (1979) CCAPM Required Return & Hedging Inferences:")
    print(f"    CCAPM Required Hurdle Return:      {receipt.ccapm_required_return_pct:>10.2f}% / year")
    print(f"    CAPM Market Benchmark Return:      {receipt.capm_benchmark_return_pct:>10.2f}% / year")
    print(f"    Consumption Pricing Wedge:         {receipt.equity_premium_puzzle_wedge_pct:>+10.2f}% (CAPM - CCAPM)")
    print(f"    Intertemporal Hedge Elasticity:    {receipt.intertemporal_hedge_elasticity:>10.2f}%")
    print(f"    Macro Hurdle Discount Rate:        {receipt.macro_hurdle_rate_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Consumption Risk Regime Classification:")
    print(f"    Macroeconomic Risk Regime:         {receipt.regime}")
    print(f"    High Consumption Exposure:         {high_str}")
    print(f"    Moderate Procyclical Consumption:  {mod_str}")
    print(f"    Defensive Consumption Hedge:       {def_str}")
    print(f"    Countercyclical Asset:             {count_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_breeden_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def bhs_prospect_command(args: argparse.Namespace) -> None:
    """CLI handler for Barberis, Huang & Santos (2001) Prospect Theory Engine."""
    import json
    from src.analytics.barberis_huang_santos import (
        evaluate_bhs_prospect_profile,
        calculate_bhs_prospect,
        verify_bhs_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    ref_price = getattr(args, "reference_price", None)
    if ref_price is not None:
        ref_price = float(ref_price)

    lam_0 = getattr(args, "lambda_zero", None)
    if lam_0 is not None:
        lam_0 = float(lam_0)

    try:
        if ref_price is not None:
            kwargs = {
                "ticker": ticker,
                "reference_price": ref_price,
            }
            if lam_0 is not None:
                kwargs["baseline_loss_aversion"] = lam_0
            receipt = calculate_bhs_prospect(**kwargs)
        else:
            receipt = evaluate_bhs_prospect_profile(
                ticker=ticker,
                reference_price_override=ref_price,
                lambda_zero_override=lam_0,
            )
    except Exception as ex:
        print(f"\nError: BHS Prospect Theory evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    acute_str = "YES (ACUTE LOSS AVERSION PANIC)" if receipt.is_acute_loss_aversion else "NO"
    mod_str = "YES (MODERATE RECESSION SENSITIVITY)" if receipt.is_moderate_sensitivity else "NO"
    ben_str = "YES (BENIGN NEUTRAL PROSPECT)" if receipt.is_benign_neutral else "NO"
    cush_str = "YES (HOUSE MONEY CUSHION)" if receipt.is_house_money_cushion else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Barberis, Huang & Santos (2001) Prospect Theory Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print(f"  Reference / Cost-Basis Price:   ${receipt.reference_price:.2f}")
    print("-" * 80)
    print("  Prior Return & Cushion State Parameters:")
    print(f"    Prior Return Relative to Ref:      {receipt.prior_return_pct:>+10.2f}%")
    print(f"    Prior Cushion State (z_t):         {receipt.prior_cushion_state_z:>10.2f} (P_ref / P_t)")
    print(f"    House Money Cushion:               {receipt.house_money_cushion_pct:>10.2f}%")
    print(f"    Dynamic Loss Aversion (lambda):    {receipt.dynamic_loss_aversion_lambda:>10.2f}x")
    print("-" * 80)
    print("  Prospect Theory Required Return & Surcharge Inferences:")
    print(f"    CAPM Market Benchmark Return:      {receipt.capm_benchmark_return_pct:>10.2f}% / year")
    print(f"    Prospective Loss Surcharge:        {receipt.prospective_loss_surcharge_pct:>+10.2f}% / year")
    print(f"    Prospective Loss Surcharge (bps):  {receipt.prospective_loss_surcharge_bps:>+10.1f} bps / year")
    print(f"    Total Prospect Hurdle Return:      {receipt.total_prospect_hurdle_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Prospect Theory Regime Classification:")
    print(f"    Behavioral Risk Regime:            {receipt.regime}")
    print(f"    Acute Loss Aversion Panic:         {acute_str}")
    print(f"    Moderate Recession Sensitivity:    {mod_str}")
    print(f"    Benign Neutral Prospect:           {ben_str}")
    print(f"    House Money Cushion:               {cush_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_bhs_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def allen_gale_command(args: argparse.Namespace) -> None:
    """CLI handler for Franklin Allen & Douglas Gale (2000) Network Contagion Engine."""
    import json
    from src.analytics.allen_gale_network import (
        evaluate_allen_gale_network_profile,
        calculate_allen_gale_network,
        verify_allen_gale_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    comp_val = getattr(args, "network_completeness", None)
    if comp_val is not None:
        comp_val = float(comp_val)

    shock_val = getattr(args, "liquidity_shock", None)
    if shock_val is not None:
        shock_val = float(shock_val)

    agg_l = getattr(args, "aggregate_liquidity", None)
    if agg_l is not None:
        agg_l = float(agg_l)

    try:
        if comp_val is not None and shock_val is not None:
            kwargs = {
                "ticker": ticker,
                "network_completeness_ratio": comp_val,
                "local_liquidity_shock_ratio": shock_val,
            }
            if agg_l is not None:
                kwargs["aggregate_liquidity_buffer"] = agg_l
            receipt = calculate_allen_gale_network(**kwargs)
        else:
            receipt = evaluate_allen_gale_network_profile(
                ticker=ticker,
                network_completeness_override=comp_val,
                liquidity_shock_override=shock_val,
            )
    except Exception as ex:
        print(f"\nError: Allen & Gale Network Contagion evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    casc_str = "YES (SYSTEMIC CASCADE COLLAPSE)" if receipt.is_systemic_cascade else "NO"
    frag_str = "YES (INCOMPLETE FRAGILE NETWORK)" if receipt.is_incomplete_fragile else "NO"
    resil_str = "YES (RESILIENT PARTIAL SHARING)" if receipt.is_resilient_sharing else "NO"
    fort_str = "YES (COMPLETE NETWORK FORTRESS)" if receipt.is_complete_fortress else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Allen & Gale (2000) Financial Network Contagion Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Financial Network Topology & Liquidity Parameters:")
    print(f"    Network Completeness Ratio:        {receipt.network_completeness_ratio:>10.2%}")
    print(f"    Localized Liquidity Shock:         {receipt.local_liquidity_shock_ratio:>10.2%}")
    print(f"    Cross-Holding Buffer Capacity:     {receipt.cross_holding_absorption_capacity:>10.2f}")
    print(f"    Unabsorbed Liquidity Deficit:      {receipt.unabsorbed_liquidity_deficit:>10.2f}")
    print("-" * 80)
    print("  Allen & Gale (2000) Network Cascade & Contagion Inferences:")
    print(f"    Contagion Cascade Multiplier:      {receipt.contagion_cascade_multiplier:>10.2f}x")
    print(f"    Systemic Contagion Index:          {receipt.systemic_contagion_index:>10.1f} / 100")
    print(f"    Network Fire-Sale Price Markdown:  {receipt.network_fire_sale_markdown_pct:>10.2f}%")
    print(f"    Systemic Hurdle Risk Surcharge:    {receipt.systemic_hurdle_surcharge_pct:>+10.2f}% / year")
    print("-" * 80)
    print("  Network Contagion Regime Classification:")
    print(f"    Architecture Topology Regime:      {receipt.regime}")
    print(f"    Systemic Cascade Collapse:         {casc_str}")
    print(f"    Incomplete Fragile Network:        {frag_str}")
    print(f"    Resilient Partial Sharing:         {resil_str}")
    print(f"    Complete Network Fortress:         {fort_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_allen_gale_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
