"""Leverage cycle, banking run, and arbitrage/equilibrium asset pricing CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def leverage_cycle_command(args: argparse.Namespace) -> None:
    """CLI handler for John Geanakoplos (2010) Leverage Cycle & Collateral Haircut Engine."""
    import json
    from src.analytics.geanakoplos_leverage_cycle import (
        evaluate_geanakoplos_leverage_profile,
        calculate_geanakoplos_leverage,
        verify_leverage_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    m_val = getattr(args, "haircut", None)
    if m_val is not None:
        m_val = float(m_val)

    m0_val = getattr(args, "baseline_haircut", None)
    if m0_val is not None:
        m0_val = float(m0_val)

    vol_val = getattr(args, "volatility", None)
    if vol_val is not None:
        vol_val = float(vol_val)

    try:
        if m_val is not None:
            kwargs = {
                "ticker": ticker,
                "collateral_haircut_m": m_val,
            }
            if m0_val is not None:
                kwargs["baseline_haircut_m0"] = m0_val
            if vol_val is not None:
                kwargs["asset_volatility"] = vol_val
            receipt = calculate_geanakoplos_leverage(**kwargs)
        else:
            receipt = evaluate_geanakoplos_leverage_profile(
                ticker=ticker,
                haircut_override=m_val,
                baseline_haircut_override=m0_val,
            )
    except Exception as ex:
        print(f"\nError: Geanakoplos Leverage Cycle evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    acute_str = "YES (ACUTE MARGIN SQUEEZE PANIC)" if receipt.is_acute_margin_squeeze else "NO"
    elev_str = "YES (ELEVATED DELEVERAGING PHASE)" if receipt.is_elevated_deleveraging else "NO"
    euph_str = "YES (EUPHORIC HIGH LEVERAGE EXPANSION)" if receipt.is_euphoric_expansion else "NO"
    prud_str = "YES (PRUDENT LOW LEVERAGE STABILITY)" if receipt.is_prudent_stability else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Geanakoplos (2010) Leverage Cycle Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Collateral Haircut & Leverage Parameters:")
    print(f"    Collateral Margin Haircut (m):     {receipt.collateral_haircut_m:>10.2%}")
    print(f"    Baseline Normal Haircut (m_0):     {receipt.baseline_haircut_m0:>10.2%}")
    print(f"    Effective Leverage Ratio (L):      {receipt.effective_leverage_ratio:>10.2f}x (1 / m)")
    print(f"    Haircut Tightening Ratio:          {receipt.haircut_tightening_ratio:>10.2f}x (m / m_0)")
    print("-" * 80)
    print("  Geanakoplos (2010) De-leveraging & Fire-Sale Inferences:")
    print(f"    Forced De-leveraging Pressure:     {receipt.forced_deleveraging_pressure:>10.1f} / 100")
    print(f"    Collateral Squeeze Markdown:       {receipt.collateral_squeeze_markdown_pct:>10.2f}%")
    print(f"    Volatility Amplification Factor:   {receipt.volatility_amplification_multiple:>10.2f}x")
    print(f"    Leverage Risk Hurdle Surcharge:    {receipt.leverage_hurdle_surcharge_pct:>+10.2f}% / year")
    print(f"    Total Leverage Hurdle Return:      {receipt.total_leverage_hurdle_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Leverage Cycle Regime Classification:")
    print(f"    Collateral Cycle Regime:           {receipt.regime}")
    print(f"    Acute Margin Squeeze Panic:        {acute_str}")
    print(f"    Elevated De-leveraging Phase:      {elev_str}")
    print(f"    Euphoric High Leverage Expansion:  {euph_str}")
    print(f"    Prudent Low Leverage Stability:    {prud_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_leverage_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def diamond_dybvig_command(args: argparse.Namespace) -> None:
    """CLI handler for Douglas W. Diamond & Philip H. Dybvig (1983) Bank Runs, Liquidity Transformation & Sequential Service Engine."""
    import json
    from src.analytics.diamond_dybvig_run import (
        evaluate_diamond_dybvig_profile,
        calculate_diamond_dybvig_run,
        verify_diamond_dybvig_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    reserve_val = getattr(args, "reserve", None)
    if reserve_val is not None:
        reserve_val = float(reserve_val)

    withdrawals_val = getattr(args, "withdrawals", None)
    if withdrawals_val is not None:
        withdrawals_val = float(withdrawals_val)

    r1_val = getattr(args, "r1", None)
    if r1_val is not None:
        r1_val = float(r1_val)

    r2_val = getattr(args, "r2", None)
    if r2_val is not None:
        r2_val = float(r2_val)

    salvage_val = getattr(args, "salvage", None)
    if salvage_val is not None:
        salvage_val = float(salvage_val)

    insured = bool(getattr(args, "insured", False))

    try:
        kwargs = {"ticker": ticker, "deposit_insurance": insured}
        if reserve_val is not None:
            kwargs["liquid_reserve_ratio"] = reserve_val
        if withdrawals_val is not None:
            kwargs["early_withdrawal_ratio"] = withdrawals_val
        if r1_val is not None:
            kwargs["r1_payout"] = r1_val
        if r2_val is not None:
            kwargs["R2_yield"] = r2_val
        if salvage_val is not None:
            kwargs["salvage_L"] = salvage_val

        receipt = evaluate_diamond_dybvig_profile(**kwargs)
    except Exception as ex:
        print(f"\nError: Diamond-Dybvig evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    run_str = "YES (SYSTEMIC COORDINATION RUN)" if receipt.is_systemic_coordination_run else "NO"
    elev_str = "YES (ELEVATED RUN HAZARD)" if receipt.is_elevated_run_hazard else "NO"
    norm_str = "YES (NORMAL STABILITY)" if receipt.is_normal_stability else "NO"
    ins_str = "YES (INSURED SAFETY)" if receipt.is_insured_safety else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Diamond & Dybvig (1983) Bank Runs & Liquidity Transformation")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print(f"  Deposit Insurance Active:       {receipt.deposit_insurance_active}")
    print("-" * 80)
    print("  Liquidity Transformation & Asset Allocation:")
    print(f"    Liquid Reserve Buffer (c):         {receipt.liquid_reserve_ratio:>10.2%}")
    print(f"    Illiquid Productive Pool (1-c):    {receipt.illiquid_asset_ratio:>10.2%}")
    print(f"    Total Liquidation Capacity:        {receipt.total_liquidation_capacity:>10.4f}x")
    print(f"    Premature Salvage Recovery (L):    {receipt.salvage_liquidation_L:>10.2%}")
    print("-" * 80)
    print("  Sequential Service & Coordination Run Dynamics:")
    print(f"    Observed Early Withdrawals (f_1):  {receipt.early_withdrawal_ratio:>10.2%}")
    print(f"    Asset Exhaustion Cutoff (f_bar):   {receipt.exhaustion_threshold_fbar:>10.2%}")
    print(f"    Short-Term Promised Return (r_1):  {receipt.r1_payout:>10.3f}x")
    print(f"    Long-Term Productive Yield (R_2):  {receipt.R2_yield:>10.3f}x")
    print(f"    Patient Depositor Payoff (v_2):    {receipt.patient_t2_expected_payoff:>10.3f}x")
    print(f"    Liquidity Mismatch Ratio (LMR):    {receipt.liquidity_mismatch_ratio:>10.2%}")
    print(f"    Fire-Sale Loss Destroyed:          {receipt.fire_sale_loss_fraction:>10.2%}")
    print(f"    Run Coordination Probability:      {receipt.run_hazard_probability:>10.1%}")
    print(f"    Distressed Asset Price:            ${receipt.distressed_asset_price:>9.2f}")
    print("-" * 80)
    print("  Diamond-Dybvig Equilibrium Regime:")
    print(f"    Active Regime:                     {receipt.regime}")
    print(f"    Systemic Coordination Run:         {run_str}")
    print(f"    Elevated Run Hazard:               {elev_str}")
    print(f"    Normal Stability:                  {norm_str}")
    print(f"    Insured Safety:                    {ins_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_diamond_dybvig_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def merton_icapm_command(args: argparse.Namespace) -> None:
    """CLI handler for Robert C. Merton (1973) Intertemporal CAPM & State Variable Hedging Engine."""
    import json
    from src.analytics.merton_icapm import (
        evaluate_merton_icapm_profile,
        verify_merton_icapm_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    mkt_prem = getattr(args, "market_premium", None)
    if mkt_prem is not None:
        mkt_prem = float(mkt_prem)

    rate_prem = getattr(args, "rate_premium", None)
    if rate_prem is not None:
        rate_prem = float(rate_prem)

    vol_prem = getattr(args, "vol_premium", None)
    if vol_prem is not None:
        vol_prem = float(vol_prem)

    rf_val = getattr(args, "rf", None)
    if rf_val is not None:
        rf_val = float(rf_val)

    try:
        kwargs = {"ticker": ticker}
        if mkt_prem is not None:
            kwargs["lambda_market"] = mkt_prem
        if rate_prem is not None:
            kwargs["lambda_rate"] = rate_prem
        if vol_prem is not None:
            kwargs["lambda_vol"] = vol_prem
        if rf_val is not None:
            kwargs["risk_free_rate"] = rf_val

        receipt = evaluate_merton_icapm_profile(**kwargs)
    except Exception as ex:
        print(f"\nError: Merton ICAPM evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    vol_str = "YES (VOLATILITY HEDGE DEFENSE)" if receipt.is_volatility_hedge_defense else "NO"
    dur_str = "YES (DURATION / INTEREST RATE STRESS)" if receipt.is_duration_stress else "NO"
    exp_str = "YES (AGGRESSIVE OPPORTUNITY EXPANSION)" if receipt.is_aggressive_expansion else "NO"
    bal_str = "YES (STEADY STATE BALANCED)" if receipt.is_steady_state else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Merton (1973) Intertemporal CAPM & State Variable Hedging")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print(f"  Historical Realized Return:     {receipt.annualized_asset_return:>+10.2f}% / year")
    print(f"  Risk-Free Rate (R_f):           {receipt.risk_free_rate_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Intertemporal Multi-Beta Factor Exposures:")
    print(f"    Market Beta (beta_M):              {receipt.market_beta:>10.4f} (Risk Price: {receipt.market_premium_pct:>+.2f}%)")
    print(f"    Term Structure Beta (beta_r):      {receipt.interest_rate_beta:>10.4f} (Risk Price: {receipt.interest_rate_premium_pct:>+.2f}%)")
    print(f"    Volatility Hedge Beta (beta_vol):  {receipt.volatility_beta:>10.4f} (Risk Price: {receipt.volatility_premium_pct:>+.2f}%)")
    print(f"    Multi-Factor Regression R^2:       {receipt.r_squared:>10.2%}")
    print("-" * 80)
    print("  Intertemporal Hedging & Hurdle Decomposition:")
    print(f"    Market Risk Contribution:          {receipt.market_risk_contribution_pct:>+10.2f}% / year")
    print(f"    Interest Rate Hedging Premium:     {receipt.rate_hedging_contribution_pct:>+10.2f}% / year")
    print(f"    Volatility Hedging Premium:        {receipt.vol_hedging_contribution_pct:>+10.2f}% / year")
    print(f"    Total State Hedging Premium:       {receipt.total_state_hedging_premium_pct:>+10.2f}% / year")
    print(f"    ICAPM Expected Excess Return:      {receipt.icapm_expected_excess_return_pct:>+10.2f}% / year")
    print(f"    ICAPM Required Hurdle Rate:        {receipt.icapm_hurdle_rate_pct:>10.2f}% / year")
    print(f"    ICAPM Intertemporal Alpha:         {receipt.icapm_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print("  Hedging Properties & Regime Classification:")
    print(f"    Volatility Hedge Asset:            {receipt.is_volatility_hedge}")
    print(f"    Interest Rate Hedge Asset:         {receipt.is_interest_rate_hedge}")
    print(f"    Active ICAPM Regime:               {receipt.regime}")
    print(f"    Volatility Hedge Defense:          {vol_str}")
    print(f"    Duration Stress:                   {dur_str}")
    print(f"    Aggressive Expansion:              {exp_str}")
    print(f"    Steady State Balanced:             {bal_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_merton_icapm_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def ross_apt_command(args: argparse.Namespace) -> None:
    """CLI handler for Stephen A. Ross (1976) Arbitrage Pricing Theory & Macro Multi-Factor Engine."""
    import json
    from src.analytics.ross_apt import (
        evaluate_ross_apt_profile,
        verify_ross_apt_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    growth_prem = getattr(args, "growth_premium", None)
    if growth_prem is not None:
        growth_prem = float(growth_prem)

    inf_prem = getattr(args, "inflation_premium", None)
    if inf_prem is not None:
        inf_prem = float(inf_prem)

    def_prem = getattr(args, "default_premium", None)
    if def_prem is not None:
        def_prem = float(def_prem)

    term_prem = getattr(args, "term_premium", None)
    if term_prem is not None:
        term_prem = float(term_prem)

    rf_val = getattr(args, "rf", None)
    if rf_val is not None:
        rf_val = float(rf_val)

    try:
        kwargs = {"ticker": ticker}
        if growth_prem is not None:
            kwargs["lambda_growth"] = growth_prem
        if inf_prem is not None:
            kwargs["lambda_inflation"] = inf_prem
        if def_prem is not None:
            kwargs["lambda_default"] = def_prem
        if term_prem is not None:
            kwargs["lambda_term"] = term_prem
        if rf_val is not None:
            kwargs["risk_free_rate"] = rf_val

        receipt = evaluate_ross_apt_profile(**kwargs)
    except Exception as ex:
        print(f"\nError: Ross APT evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    buy_str = "YES (STATISTICAL UNDERPRICING ALPHA)" if receipt.is_arbitrage_buy else "NO"
    sell_str = "YES (STATISTICAL OVERPRICING DEFICIT)" if receipt.is_arbitrage_sell else "NO"
    macro_str = "YES (SYSTEMIC FACTOR RISK DOMINANCE)" if receipt.is_macro_dominated else "NO"
    idle_str = "YES (FAIRLY PRICED NO-ARBITRAGE EQUILIBRIUM)" if receipt.is_idiosyncratic_idle else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Stephen A. Ross (1976) Arbitrage Pricing Theory (APT)")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Latest Market Price:            ${receipt.latest_price:.2f}")
    print(f"  Historical Realized Return:     {receipt.annualized_asset_return_pct:>+10.2f}% / year")
    print(f"  Risk-Free Benchmark (R_f):      {receipt.risk_free_rate_pct:>10.2f}% / year")
    print("-" * 80)
    print("  Chen-Roll-Ross (1986) Systematic Macroeconomic Loadings:")
    print(f"    Growth Factor Loading (b_growth):  {receipt.growth_factor_beta:>10.4f} (Risk Price: {receipt.growth_premium_pct:>+.2f}%)")
    print(f"    Inflation Shock Beta (b_inf):      {receipt.inflation_factor_beta:>10.4f} (Risk Price: {receipt.inflation_premium_pct:>+.2f}%)")
    print(f"    Credit Default Beta (b_def):       {receipt.default_factor_beta:>10.4f} (Risk Price: {receipt.default_premium_pct:>+.2f}%)")
    print(f"    Term Structure Beta (b_term):      {receipt.term_factor_beta:>10.4f} (Risk Price: {receipt.term_premium_pct:>+.2f}%)")
    print("-" * 80)
    print("  Variance & Factor Risk Premium Decomposition:")
    print(f"    Growth Risk Contribution:          {receipt.growth_risk_contribution_pct:>+10.2f}% / year")
    print(f"    Inflation Risk Contribution:       {receipt.inflation_risk_contribution_pct:>+10.2f}% / year")
    print(f"    Default Risk Contribution:         {receipt.default_risk_contribution_pct:>+10.2f}% / year")
    print(f"    Term Structure Contribution:       {receipt.term_risk_contribution_pct:>+10.2f}% / year")
    print(f"    Total Systematic Risk Premium:     {receipt.total_systematic_risk_premium_pct:>+10.2f}% / year")
    print(f"    APT Expected No-Arbitrage Return:  {receipt.apt_expected_return_pct:>10.2f}% / year")
    print(f"    Arbitrage Spread (Delta_APT):      {receipt.apt_arbitrage_spread_pct:>+10.2f}% / year")
    print(f"    Systematic Variance Ratio:         {receipt.systematic_variance_ratio_pct:>10.2f}%")
    print(f"    Idiosyncratic Variance Ratio:      {receipt.idiosyncratic_variance_ratio_pct:>10.2f}%")
    print("-" * 80)
    print("  APT Equilibrium Regime Classification:")
    print(f"    Active APT Regime:                 {receipt.regime}")
    print(f"    Arbitrage Buy Opportunity:         {buy_str}")
    print(f"    Arbitrage Sell Overpricing:        {sell_str}")
    print(f"    Macro Factor Dominated:            {macro_str}")
    print(f"    Idiosyncratic Idle Equilibrium:    {idle_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_ross_apt_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def dssw_command(args: argparse.Namespace) -> None:
    """CLI handler for De Long, Shleifer, Summers & Waldmann (1990) Noise Trader Risk Engine."""
    import json
    from src.analytics.dssw_noise_trader_risk import (
        evaluate_dssw_profile,
        verify_dssw_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    mu_val = getattr(args, "mean_sentiment", None)
    if mu_val is not None:
        mu_val = float(mu_val)

    st_val = getattr(args, "shock", None)
    if st_val is not None:
        st_val = float(st_val)

    var_val = getattr(args, "variance", None)
    if var_val is not None:
        var_val = float(var_val)

    gamma_val = getattr(args, "risk_aversion", None)
    if gamma_val is not None:
        gamma_val = float(gamma_val)

    rf_val = getattr(args, "rf", None)
    if rf_val is not None:
        rf_val = float(rf_val)

    try:
        kwargs = {"ticker": ticker}
        if mu_val is not None:
            kwargs["mean_sentiment_override"] = mu_val
        if st_val is not None:
            kwargs["sentiment_shock_override"] = st_val
        if var_val is not None:
            kwargs["sentiment_variance_override"] = var_val
        if gamma_val is not None:
            kwargs["risk_aversion"] = gamma_val
        if rf_val is not None:
            kwargs["risk_free_rate"] = rf_val

        receipt = evaluate_dssw_profile(**kwargs)
    except Exception as ex:
        print(f"\nError: DSSW Noise Trader Risk evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    euph_str = "YES (SENTIMENT EUPHORIA)" if receipt.is_sentiment_euphoria else "NO"
    panic_str = "YES (PANIC DEPRESSION WEDGE)" if receipt.is_panic_depression else "NO"
    risk_str = "YES (CREATE-SPACE ARBITRAGE RISK DOMINATED)" if receipt.is_arbitrage_risk_dominated else "NO"
    fund_str = "YES (RATIONAL FUNDAMENTAL EQUILIBRIUM)" if receipt.is_fundamental_equilibrium else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: De Long, Shleifer, Summers & Waldmann (1990) Noise Trader Risk")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Fundamental Intrinsic Value:    ${receipt.fundamental_price:.2f}")
    print(f"  DSSW Equilibrium Market Price:  ${receipt.dssw_market_price:.2f}")
    print(f"  Mispricing Dollar Wedge:        ${receipt.mispricing_dollar_wedge:>+9.2f} ({receipt.mispricing_percentage_pct:>+6.2f}%)")
    print("-" * 80)
    print("  Noise Trader Sentiment & Arbitrage Risk Parameters:")
    print(f"    Average Sentiment Bias (mu):       {receipt.mean_sentiment_mu:>+10.4f}")
    print(f"    Active Sentiment Shock (S_t):      {receipt.active_sentiment_shock:>+10.4f}")
    print(f"    Sentiment Variance (sigma_S^2):    {receipt.sentiment_variance_sigma_sq:>10.4f}")
    print(f"    Arbitrageur Risk Aversion (gamma): {receipt.risk_aversion_gamma:>10.2f}")
    print(f"    Discount / Risk-Free Rate (r):     {receipt.risk_free_rate_pct:>10.2f}% / year")
    print("-" * 80)
    print("  DSSW Equilibrium Component Price Breakdown:")
    print(f"    Persistent Sentiment Premium:      ${receipt.persistent_bias_premium_dollar:>+9.2f}")
    print(f"    Transitory Sentiment Wedge:        ${receipt.transitory_shock_wedge_dollar:>+9.2f}")
    print(f"    Create-Space Volatility Discount: -${receipt.create_space_discount_dollar:>9.2f}")
    print("-" * 80)
    print("  Noise Trader Performance & Limits of Arbitrage:")
    print(f"    Return Differential (E[R_N] - E[R_A]): {receipt.expected_return_differential_pct:>+8.2f}% / year")
    print(f"    Noise Traders Outperforming Arbs:      {receipt.is_noise_trader_outperforming}")
    print("-" * 80)
    print("  DSSW Equilibrium Regime:")
    print(f"    Active Regime:                     {receipt.regime}")
    print(f"    Sentiment Euphoria:                {euph_str}")
    print(f"    Panic Depression:                  {panic_str}")
    print(f"    Arbitrage Risk Dominated:          {risk_str}")
    print(f"    Fundamental Equilibrium:           {fund_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_dssw_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def black_leverage_command(args: argparse.Namespace) -> None:
    """CLI handler for Fischer Black (1976) & Campbell-Hentschel (1992) Leverage Effect Engine."""
    import json
    from src.analytics.black_leverage_effect import (
        evaluate_black_leverage_profile,
        verify_black_leverage_audit_digest,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    debt_val = getattr(args, "debt", None)
    if debt_val is not None:
        debt_val = float(debt_val)

    vol_val = getattr(args, "asset_vol", None)
    if vol_val is not None:
        vol_val = float(vol_val)

    feedback_val = getattr(args, "feedback", None)
    if feedback_val is not None:
        feedback_val = float(feedback_val)

    try:
        kwargs = {"ticker": ticker}
        if debt_val is not None:
            kwargs["debt_per_share_override"] = debt_val
        if vol_val is not None:
            kwargs["asset_volatility_override"] = vol_val
        if feedback_val is not None:
            kwargs["feedback_elasticity"] = feedback_val

        receipt = evaluate_black_leverage_profile(**kwargs)
    except Exception as ex:
        print(f"\nError: Black Leverage Effect evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    acute_str = "YES (ACUTE LEVERAGE AMPLIFICATION)" if receipt.is_acute_leverage_amplification else "NO"
    feed_str = "YES (VOLATILITY FEEDBACK CASCADE)" if receipt.is_volatility_feedback_cascade else "NO"
    unlev_str = "YES (UNLEVERED INSULATION)" if receipt.is_unlevered_insulation else "NO"
    mild_str = "YES (MILD ASYMMETRY STABILITY)" if receipt.is_mild_asymmetry_stability else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Black (1976) & Campbell-Hentschel (1992) Leverage Effect")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Current Stock Price:            ${receipt.market_price:.2f}")
    print(f"  Debt per Share:                 ${receipt.debt_per_share:.2f}")
    print(f"  Debt-to-Equity Ratio (D/E):      {receipt.debt_to_equity_ratio:>10.2f}x")
    print("-" * 80)
    print("  Capital Structure & Volatility Amplification:")
    print(f"    Intrinsic Asset Volatility:        {receipt.asset_volatility_pct:>10.2f}% / year")
    print(f"    Equity Volatility \\sigma_E(P):      {receipt.equity_volatility_pct:>10.2f}% / year")
    print(f"    Leverage Volatility Multiplier:    {receipt.leverage_volatility_multiplier:>10.2f}x (1 + D/P)")
    print(f"    Price Sensitivity (d\\sigma_E/dP):   {receipt.volatility_price_sensitivity:>10.6f}")
    print("-" * 80)
    print("  Empirical Asymmetry & Volatility Feedback:")
    print(f"    Upside Return Volatility:          {receipt.realized_upside_volatility_pct:>10.2f}% / year")
    print(f"    Downside Return Volatility:        {receipt.realized_downside_volatility_pct:>10.2f}% / year")
    print(f"    Volatility Asymmetry Ratio (VAR):  {receipt.volatility_asymmetry_ratio:>10.2f}x")
    print(f"    Volatility Feedback Markdown:     -${receipt.volatility_feedback_discount_dollar:>9.2f} (-{receipt.volatility_feedback_discount_pct:.1f}%)")
    print(f"    Feedback Adjusted Price:          ${receipt.feedback_adjusted_price:>9.2f}")
    print("-" * 80)
    print("  Leverage & Asymmetry Regime:")
    print(f"    Active Regime:                     {receipt.regime}")
    print(f"    Acute Leverage Amplification:      {acute_str}")
    print(f"    Volatility Feedback Cascade:       {feed_str}")
    print(f"    Unlevered Insulation:              {unlev_str}")
    print(f"    Mild Asymmetry Stability:          {mild_str}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):            {receipt.audit_digest[:16]}... (Verified: {verify_black_leverage_audit_digest(receipt)})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def lucas_tree_command(args: argparse.Namespace) -> None:
    """CLI handler for Robert E. Lucas Jr. (1978) Pure Exchange Tree Equilibrium Engine."""
    import json
    from src.analytics.lucas_tree_equilibrium import (
        calculate_lucas_tree_equilibrium,
        evaluate_lucas_tree_profile,
        persist_lucas_tree_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta = getattr(args, "beta", None)
    beta_val = float(beta) if beta is not None else 0.96

    gamma = getattr(args, "gamma", None)
    gamma_val = float(gamma) if gamma is not None else 2.50

    growth_mean = getattr(args, "growth_mean", None)
    growth_vol = getattr(args, "growth_vol", None)
    dividend = getattr(args, "current_dividend", None)

    try:
        if growth_mean is not None and growth_vol is not None:
            div_val = float(dividend) if dividend is not None else 2.0
            receipt = calculate_lucas_tree_equilibrium(
                current_dividend=div_val,
                subjective_discount_factor=beta_val,
                relative_risk_aversion=gamma_val,
                dividend_growth_mean=float(growth_mean),
                dividend_growth_vol=float(growth_vol),
                ticker=ticker,
            )
        else:
            receipt = evaluate_lucas_tree_profile(
                prices=[],
                ticker=ticker,
                beta=beta_val,
                gamma=gamma_val,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_lucas_tree_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Lucas Tree Equilibrium evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Robert E. Lucas Jr. (1978) Pure Exchange Tree Equilibrium")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Current Dividend Payout (D_t):  ${receipt.current_dividend:.2f}")
    print(f"  Subjective Discount Factor (beta): {receipt.subjective_discount_factor:.4f}")
    print(f"  Relative Risk Aversion (gamma): {receipt.relative_risk_aversion:.2f}")
    print("-" * 80)
    print("  Dividend Growth Process ln(g) ~ N(mu, sigma^2):")
    print(f"    Expected Dividend Growth (mu):  {receipt.dividend_growth_mean * 100:.2f}% / period")
    print(f"    Dividend Growth Volatility (sigma): {receipt.dividend_growth_vol * 100:.2f}%")
    print(f"    Expected Gross Growth E[g]:    {receipt.expected_dividend_growth:.4f}x")
    print("-" * 80)
    print("  Equilibrium Asset Pricing & Transversality:")
    print(f"    Transversality Ratio (kappa):   {receipt.transversality_ratio:.4f} (< 1.0 required)")
    print(f"    Transversality Satisfied:       {'YES' if receipt.transversality_satisfied else 'NO (BUBBLE)'}")
    print(f"    Price-Dividend Ratio (P/D):     {receipt.price_dividend_ratio:.2f}x")
    print(f"    Theoretical Equilibrium Price:  ${receipt.equilibrium_price:.2f}")
    print("-" * 80)
    print("  Return Dynamics & Hansen-Jagannathan Bounds:")
    print(f"    Risk-Free Gross Rate (R_f):     {receipt.risk_free_gross_rate:.4f} ({(receipt.risk_free_gross_rate - 1.0) * 100:.2f}%)")
    print(f"    Expected Equity Return E[R]:    {receipt.expected_equity_gross_return:.4f} ({(receipt.expected_equity_gross_return - 1.0) * 100:.2f}%)")
    print(f"    Theoretical Equity Premium:     {receipt.equity_premium * 100:.2f}%")
    print(f"    Hansen-Jagannathan Bound:       {receipt.hansen_jagannathan_bound:.4f} (Max Sharpe)")
    print("-" * 80)
    print(f"  Lucas Regime:                   {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def harrison_kreps_command(args: argparse.Namespace) -> None:
    """CLI handler for J. Michael Harrison & David M. Kreps (1978) Speculative Disagreement & Resale Engine."""
    import json
    from src.analytics.harrison_kreps_resale import (
        calculate_harrison_kreps_equilibrium,
        evaluate_harrison_kreps_profile,
        persist_harrison_kreps_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta = getattr(args, "beta", None)
    beta_val = float(beta) if beta is not None else 0.95

    spread = getattr(args, "belief_spread", None)
    spread_val = float(spread) if spread is not None else 0.20

    try:
        receipt = evaluate_harrison_kreps_profile(
            prices=[],
            ticker=ticker,
            discount_factor=beta_val,
            belief_spread_override=spread_val,
        )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_harrison_kreps_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Harrison-Kreps evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Harrison & Kreps (1978) Speculative Disagreement & Resale Option")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Discount Factor (beta):         {receipt.discount_factor:.4f}")
    print(f"  Belief Divergence Spread:       {receipt.belief_divergence * 100:.1f}%")
    print(f"  Number of Dividend States:      {receipt.states_count}")
    print("-" * 80)
    print("  State Pricing & Resale Option Premium Decomposition:")
    for s in range(receipt.states_count):
        d_val = receipt.dividend_states[s]
        p_val = receipt.equilibrium_prices[s]
        va_val = receipt.fundamental_val_A[s]
        vb_val = receipt.fundamental_val_B[s]
        vmax_val = receipt.max_fundamental_val[s]
        resale_val = receipt.resale_option_premia[s]
        bubble_val = receipt.speculative_bubble_ratios[s] * 100.0
        owner = receipt.active_owner_states[s]

        print(f"    State {s} [Dividend D={d_val:.2f}]:")
        print(f"      Equilibrium Price P*(s):     ${p_val:>8.2f} (Active Owner: {owner})")
        print(f"      Fundamental Buy-Hold V_A:    ${va_val:>8.2f} | V_B: ${vb_val:>8.2f} (V_max: ${vmax_val:>8.2f})")
        print(f"      Resale Option Premium:      +${resale_val:>8.2f} ({bubble_val:.1f}% of Price)")
    print("-" * 80)
    print("  Aggregate Speculative Dynamics:")
    print(f"    Mean Resale Option Premium:   ${receipt.mean_resale_premium:.2f}")
    print(f"    Mean Speculative Bubble Ratio: {receipt.mean_bubble_ratio * 100:.2f}%")
    print(f"    Active Harrison-Kreps Regime:  {receipt.regime}")
    print("-" * 80)
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def brennan_agency_command(args: argparse.Namespace) -> None:
    """CLI handler for Michael J. Brennan (1998) Two-Beta Agency Asset Pricing Engine."""
    import json
    from src.analytics.brennan_agency_pricing import (
        calculate_brennan_agency_pricing,
        evaluate_brennan_agency_profile,
        persist_brennan_agency_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    beta_m = getattr(args, "beta_m", None)
    beta_b = getattr(args, "beta_b", None)
    inst_share = getattr(args, "inst_share", None)
    tracking_aversion = getattr(args, "tracking_aversion", None)

    try:
        if beta_m is not None and beta_b is not None:
            receipt = calculate_brennan_agency_pricing(
                beta_market=float(beta_m),
                beta_benchmark=float(beta_b),
                institutional_share=float(inst_share) if inst_share is not None else 0.70,
                tracking_aversion_rel=float(tracking_aversion) if tracking_aversion is not None else 5.0,
                ticker=ticker,
            )
        else:
            receipt = evaluate_brennan_agency_profile(
                asset_prices=[],
                ticker=ticker,
                institutional_share=float(inst_share) if inst_share is not None else 0.70,
                tracking_aversion=float(tracking_aversion) if tracking_aversion is not None else 5.0,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_brennan_agency_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Brennan Agency Pricing evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Michael J. Brennan (1998) Two-Beta Agency Asset Pricing")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Market Beta (beta_M):           {receipt.beta_market:.2f}")
    print(f"  Benchmark Beta (beta_B):        {receipt.beta_benchmark:.2f}")
    print(f"  Benchmark Overweight Ratio:     {receipt.benchmark_overweight_ratio:.2f}x (beta_B / beta_M)")
    print("-" * 80)
    print("  Institutional Delegation & Tracking Penalties:")
    print(f"    Institutional Wealth Share:    {receipt.institutional_share * 100:.1f}%")
    print(f"    Absolute Risk Aversion (gamma): {receipt.risk_aversion_abs:.2f}")
    print(f"    Tracking Error Penalty (gamma): {receipt.tracking_aversion_rel:.2f}")
    print(f"    Agency Risk Intensity (lambda): {receipt.agency_risk_intensity * 100:.4f}%")
    print("-" * 80)
    print("  Asset Pricing & Agency Alpha Decomposition:")
    print(f"    Standard CAPM Expected Return: {receipt.expected_return_capm * 100:.2f}%")
    print(f"    Brennan Agency Expected Return: {receipt.expected_return_agency * 100:.2f}%")
    print(f"    Agency Distortion Spread:      {receipt.agency_distortion_spread * 100:+.2f}%")
    print(f"    Agency Alpha Premium:          {receipt.agency_alpha * 100:+.2f}%")
    print("-" * 80)
    print(f"  Brennan Agency Regime:          {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")


def shleifer_vishny_command(args: argparse.Namespace) -> None:
    """CLI handler for Andrei Shleifer & Robert W. Vishny (1997) Limits of Arbitrage Engine."""
    import json
    from src.analytics.shleifer_vishny_arbitrage import (
        calculate_shleifer_vishny_equilibrium,
        evaluate_shleifer_vishny_profile,
        persist_shleifer_vishny_record,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    fund_val = getattr(args, "fundamental_val", None)
    shock_sev = getattr(args, "shock_severity", None)
    flow_sens = getattr(args, "flow_sensitivity", None)
    capital = getattr(args, "capital", None)
    cap_val = float(capital) if capital is not None else 1000.0
    flow_val = float(flow_sens) if flow_sens is not None else 1.20

    try:
        if fund_val is not None and shock_sev is not None:
            v_val = float(fund_val)
            p0_val = v_val * 0.90
            p1_val = p0_val * (1.0 - float(shock_sev))
            receipt = calculate_shleifer_vishny_equilibrium(
                fundamental_value=v_val,
                initial_price=p0_val,
                adverse_shock_price=p1_val,
                flow_sensitivity=flow_val,
                initial_capital=cap_val,
                ticker=ticker,
            )
        else:
            receipt = evaluate_shleifer_vishny_profile(
                prices=[],
                ticker=ticker,
                flow_sensitivity=flow_val,
                initial_capital=cap_val,
            )

        db_path = getattr(args, "db_path", "data/nextomni_stock.db")
        persist_shleifer_vishny_record(receipt, db_path=db_path)
    except Exception as ex:
        print(f"\nError: Shleifer-Vishny evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Shleifer & Vishny (1997) Limits of Arbitrage & PBA Engine")
    print("=" * 80)
    print(f"  Security / Ticker:              {receipt.ticker}")
    print(f"  Fundamental Liquidation Value:  ${receipt.fundamental_value:.2f}")
    print(f"  Initial Market Price (P_0):     ${receipt.initial_price:.2f}")
    print(f"  Adverse Shock Price (P_1):      ${receipt.adverse_shock_price:.2f}")
    print(f"  Initial Mispricing:             ${receipt.initial_mispricing_dollar:.2f} ({receipt.initial_mispricing_pct * 100:.2f}%)")
    print("-" * 80)
    print("  Performance-Based Arbitrage & Capital Structure:")
    print(f"    Initial Arbitrage Capital:     ${receipt.initial_capital:.2f}")
    print(f"    Optimal Position (x_0*):       {receipt.optimal_initial_position:.2f} units (${receipt.capital_deployed:.2f} deployed)")
    print(f"    Precautionary Cash Buffer:     ${receipt.cash_buffer:.2f}")
    print(f"    Investor Flow Sensitivity (a): {receipt.flow_sensitivity:.2f}x")
    print("-" * 80)
    print("  Interim Widening & Distress Liquidation Risk:")
    print(f"    Interim Mark-to-Market Loss:   {receipt.interim_loss_pct * 100:.2f}%")
    print(f"    Redemption Cash Call:          ${receipt.redemption_amount:.2f}")
    print(f"    Forced Fire-Sale Liquidation:  {receipt.forced_liquidation_units:.2f} units ({receipt.forced_liquidation_pct * 100:.2f}% of holding)")
    print(f"    Residual Mispricing Ratio:     {receipt.residual_mispricing_ratio * 100:.2f}%")
    print("-" * 80)
    print(f"  Limits-of-Arbitrage Regime:     {receipt.regime}")
    print(f"  HMAC Signature:                 {receipt.hmac_signature[:16]}... (Sealed)")
    print(f"  Timestamp:                      {receipt.timestamp}")
    print("=" * 80 + "\n")
