"""Behavioral attention, macro-asset pricing, and liquidity spiral CLI commands for NextOmni Stock."""

import argparse

from src.security.validators import validate_ticker


def attention_command(args: argparse.Namespace) -> None:
    """Evaluate Barber & Odean (2008) & Da, Engelberg & Gao (2011) Retail Attention Spike & Reversal."""
    import json
    from src.analytics.attention_salience import evaluate_attention_salience_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    asvi = getattr(args, "asvi", None)
    if asvi is not None:
        asvi = float(asvi)
    abn_vol = getattr(args, "abnormal_volume", None)
    if abn_vol is not None:
        abn_vol = float(abn_vol)
    ext_ret = getattr(args, "extreme_return", None)
    if ext_ret is not None:
        ext_ret = float(ext_ret)
    ret_imb = getattr(args, "retail_buy_imbalance", None)
    if ret_imb is not None:
        ret_imb = float(ret_imb)

    try:
        receipt = evaluate_attention_salience_profile(
            ticker=ticker,
            abnormal_svi_log_change=asvi,
            abnormal_volume_ratio=abn_vol,
            extreme_day_return=ext_ret,
            retail_buy_imbalance=ret_imb,
        )
    except Exception as ex:
        print(f"\nError: Retail Attention Salience evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    comp_str = "YES (UNDER-THE-RADAR STEADY COMPOUNDER)" if receipt.is_under_the_radar_compounder else "NO"
    trap_str = "YES (GLITTER ATTENTION BUYING CLIMAX TRAP)" if receipt.is_glitter_buying_climax_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Barber & Odean (2008) & Da et al. (2011) Attention Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Retail Search Attention & Salience Inputs:")
    print(f"    Abnormal Search Volume (ASVI):  {receipt.abnormal_svi_log_change:>+10.4f} (log vs 8-wk median)")
    print(f"    Abnormal Trading Volume Ratio:  {receipt.abnormal_volume_ratio:>10.2f}x")
    print(f"    Extreme 1-Day Salient Return:   {receipt.extreme_day_return:>+10.2%}")
    print(f"    Retail Buy Order Imbalance:     {receipt.retail_buy_imbalance:>+10.2f}")
    print("-" * 80)
    print("  Barber-Odean & Da-Engelberg-Gao Inferences:")
    print(f"    Barber-Odean Salience (BASS):   {receipt.barber_odean_salience_score:>10.4f} / 3.00")
    print(f"    Retail Reversal Overhang (ARRO):{receipt.retail_reversal_overhang_index:>10.4f} / 3.50")
    print(f"    1-2 Wk Transient Price Boost:   +{receipt.short_term_pressure_bps:>9.1f} bps")
    print("-" * 80)
    print("  Attention Regime & Post-Spike Reversal Projections:")
    print(f"    Attention Salience Regime:      {receipt.regime}")
    print(f"    Under-the-Radar Compounder:     {comp_str}")
    print(f"    Glitter Buying Climax Trap:     {trap_str}")
    print(f"    Expected Reversal-Adj. Alpha:   {receipt.expected_reversal_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def benchmark_mandate_command(args: argparse.Namespace) -> None:
    """Evaluate Baker, Bradley & Wurgler (2011) Institutional Benchmark Mandate & Tracking-Error Engine."""
    import json
    from src.analytics.benchmark_mandate import evaluate_benchmark_mandate_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    beta = getattr(args, "beta", None)
    if beta is not None:
        beta = float(beta)
    mkt_vol = getattr(args, "market_vol", None)
    if mkt_vol is not None:
        mkt_vol = float(mkt_vol)
    idio_vol = getattr(args, "idio_vol", None)
    if idio_vol is not None:
        idio_vol = float(idio_vol)
    erp = getattr(args, "market_premium", None)
    if erp is not None:
        erp = float(erp)
    inst_share = getattr(args, "inst_benchmarked_share", None)
    if inst_share is not None:
        inst_share = float(inst_share)

    try:
        receipt = evaluate_benchmark_mandate_profile(
            ticker=ticker,
            capm_beta=beta,
            market_volatility_ann=mkt_vol,
            idiosyncratic_volatility_ann=idio_vol,
            expected_market_risk_premium_pct=erp,
            benchmarked_institutional_share=inst_share,
        )
    except Exception as ex:
        print(f"\nError: Institutional Benchmark Mandate evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    haven_str = "YES (NEGLECTED LOW-BETA ALPHA HAVEN)" if receipt.is_neglected_low_beta_haven else "NO"
    trap_str = "YES (CROWDED HIGH-BETA LEVERAGE TRAP)" if receipt.is_crowded_high_beta_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Baker, Bradley & Wurgler (2011) Benchmark Mandate Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Beta, Volatility & Institutional Mandate Inputs:")
    print(f"    CAPM Beta (beta_i):             {receipt.capm_beta:>10.2f}")
    print(f"    Market Volatility (sigma_M):    {receipt.market_volatility_ann:>10.1%}")
    print(f"    Idiosyncratic Vol (sigma_e):    {receipt.idiosyncratic_volatility_ann:>10.1%}")
    print(f"    Expected Market Risk Premium:   {receipt.expected_market_risk_premium_pct:>10.2f}%")
    print(f"    Benchmarked Institutional Share:{receipt.benchmarked_institutional_share:>10.1%}")
    print("-" * 80)
    print("  Baker-Bradley-Wurgler (2011) Tracking-Error Inferences:")
    print(f"    Single-Stock Tracking Error:    {receipt.single_stock_tracking_error:>10.2%}")
    print(f"    Active Return Alpha Hurdle:     {receipt.active_return_alpha_hurdle_pct:>+10.2f}% / yr")
    print(f"    Institutional Crowding Wedge:   {receipt.institutional_crowding_wedge:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Mandate Regime & Unconstrained Alpha Projections:")
    print(f"    Benchmark Mandate Regime:       {receipt.regime}")
    print(f"    Neglected Low-Beta Haven:       {haven_str}")
    print(f"    Crowded High-Beta Trap:         {trap_str}")
    print(f"    Expected Unconstrained Alpha:   {receipt.expected_unconstrained_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def cgo_command(args: argparse.Namespace) -> None:
    """Evaluate Grinblatt & Han (2005) & Frazzini (2006) Capital Gains Overhang & Disposition Effect."""
    import json
    from src.analytics.capital_gains_overhang import evaluate_capital_gains_overhang_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    ref_price = getattr(args, "reference_price", None)
    if ref_price is not None:
        ref_price = float(ref_price)
    turnover = getattr(args, "daily_turnover", None)
    if turnover is not None:
        turnover = float(turnover)
    news = getattr(args, "news_surprise", None)
    if news is not None:
        news = float(news)
    shield = getattr(args, "institutional_disposition_shield", None)
    if shield is not None:
        shield = float(shield)

    try:
        receipt = evaluate_capital_gains_overhang_profile(
            ticker=ticker,
            aggregate_reference_price=ref_price,
            avg_daily_turnover=turnover,
            news_surprise_score=news,
            institutional_rationality_shield=shield,
        )
    except Exception as ex:
        print(f"\nError: Capital Gains Overhang evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (GAIN OVERHANG CONTINUATION LEADER)" if receipt.is_gain_overhang_leader else "NO"
    trap_str = "YES (LOSS-AVERSION LOCK-IN TRAP)" if receipt.is_loss_lock_in_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Grinblatt & Han (2005) & Frazzini (2006) CGO Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Mental-Accounting Cost Basis & Fundamental News Inputs:")
    print(f"    Aggregate Reference Price (R_t):${receipt.aggregate_reference_price:>10.2f}")
    print(f"    Average Daily Share Turnover:   {receipt.avg_daily_turnover:>10.2%}")
    print(f"    Fundamental News Surprise:      {receipt.news_surprise_score:>+10.2f} SD")
    print(f"    Institutional Rationality Shield:{receipt.institutional_rationality_shield:>9.1%}")
    print("-" * 80)
    print("  Grinblatt-Han & Frazzini Disposition Inferences:")
    print(f"    Capital Gains Overhang (CGO_t): {receipt.capital_gains_overhang:>+10.2%}")
    print(f"    News x CGO Alignment Mult.:     {receipt.news_overhang_alignment_mult:>10.2f}x")
    print(f"    Disposition Impulse (FDUI_t):   {receipt.frazzini_disposition_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Disposition Regime & Drift Alpha Projections:")
    print(f"    Capital Gains Overhang Regime:  {receipt.regime}")
    print(f"    Gain Overhang Leader:           {lead_str}")
    print(f"    Loss-Aversion Lock-In Trap:     {trap_str}")
    print(f"    Expected Disposition Alpha:     {receipt.expected_cgo_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def high52_command(args: argparse.Namespace) -> None:
    """CLI handler for George & Hwang (2004) 52-Week High Psychological Anchoring Engine."""
    import json
    from src.analytics.fifty_two_week_high import evaluate_fifty_two_week_high_profile

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    high_52w = getattr(args, "high_52w", None)
    if high_52w is not None:
        high_52w = float(high_52w)
    low_52w = getattr(args, "low_52w", None)
    if low_52w is not None:
        low_52w = float(low_52w)
    past_ret = getattr(args, "past_return", None)
    if past_ret is not None:
        past_ret = float(past_ret)
    vol_ratio = getattr(args, "breakout_volume_ratio", None)
    if vol_ratio is not None:
        vol_ratio = float(vol_ratio)

    try:
        receipt = evaluate_fifty_two_week_high_profile(
            ticker=ticker,
            high_52w=high_52w,
            low_52w=low_52w,
            past_return_20d=past_ret,
            breakout_volume_ratio=vol_ratio,
        )
    except Exception as ex:
        print(f"\nError: 52-Week High Anchoring evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (52W-HIGH ANCHOR BREAKOUT LEADER)" if receipt.is_52w_high_breakout_leader else "NO"
    trap_str = "YES (DEEP 52W-ANCHOR OVERHANG TRAP)" if receipt.is_deep_anchor_overhang_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: George & Hwang (2004) 52-Week High Anchoring Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  52-Week Extremum & Past Return Inputs:")
    print(f"    52-Week High Anchor (H_52,t):   ${receipt.high_52w:>10.2f}")
    print(f"    52-Week Low Bound (L_52,t):     ${receipt.low_52w:>10.2f}")
    print(f"    Recent 20d Return (PRET_t):     {receipt.past_return_20d:>+10.2%}")
    print(f"    Breakout Volume Ratio:          {receipt.breakout_volume_ratio:>10.2f}x")
    print("-" * 80)
    print("  George-Hwang Psychological Anchoring Inferences:")
    print(f"    Nearness to 52W High (NH_52,t): {receipt.nearness_to_52w_high:>10.2%}")
    print(f"    52-Week Range Position:         {receipt.range_position_52w:>10.2%}")
    print(f"    George-Hwang Impulse (GHAI_t):  {receipt.george_hwang_anchoring_impulse:>+10.4f} [-2.0..+2.5]")
    print("-" * 80)
    print("  Anchoring Regime & Drift Alpha Projections:")
    print(f"    52-Week High Regime:            {receipt.regime}")
    print(f"    52W-High Breakout Leader:       {lead_str}")
    print(f"    Deep Anchor Overhang Trap:      {trap_str}")
    print(f"    Expected Anchoring Alpha:       {receipt.expected_anchoring_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def pastor_veronesi_command(args: argparse.Namespace) -> None:
    """CLI handler for Pástor & Veronesi (2003, 2006) Learning & Uncertainty Convexity Engine."""
    import json
    from src.analytics.pastor_veronesi_uncertainty import (
        evaluate_pastor_veronesi_uncertainty_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    psi = getattr(args, "expected_excess_profitability", None)
    if psi is not None:
        psi = float(psi)
    sigma0 = getattr(args, "prior_uncertainty", None)
    if sigma0 is not None:
        sigma0 = float(sigma0)
    age = getattr(args, "firm_age_years", None)
    if age is not None:
        age = float(age)
    ret = getattr(args, "retention_ratio", None)
    if ret is not None:
        ret = float(ret)
    mb = getattr(args, "observed_mb", None)
    if mb is not None:
        mb = float(mb)

    try:
        receipt = evaluate_pastor_veronesi_uncertainty_profile(
            ticker=ticker,
            expected_excess_profitability=psi,
            prior_profitability_uncertainty=sigma0,
            firm_learning_age_years=age,
            retention_ratio=ret,
            observed_market_to_book=mb,
        )
    except Exception as ex:
        print(f"\nError: Pástor-Veronesi Uncertainty evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (CONVEX GROWTH LEARNING LEADER)" if receipt.is_convex_learning_leader else "NO"
    trap_str = "YES (EXTRAPOLATIVE UNCERTAINTY BUBBLE TRAP)" if receipt.is_uncertainty_bubble_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Pástor & Veronesi (2003, 2006) Learning & Convexity Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Fundamental Profitability & Bayesian Learning Inputs:")
    print(f"    Expected Excess ROE (psi_hat):  {receipt.expected_excess_profitability:>+10.2%}")
    print(f"    Prior Uncertainty (sigma_0):    {receipt.prior_profitability_uncertainty:>10.2%}")
    print(f"    Firm Learning Age (T_age):      {receipt.firm_learning_age_years:>10.2f} yrs")
    print(f"    Earnings Retention (b_ret):     {receipt.retention_ratio:>10.2%}")
    print(f"    Observed Market-to-Book (M/B):  {receipt.observed_market_to_book:>10.2f}x")
    print("-" * 80)
    print("  Pástor-Veronesi Bayesian & Convexity Inferences:")
    print(f"    Posterior Uncertainty (sigma):  {receipt.posterior_profitability_uncertainty:>10.2%}")
    print(f"    Convexity Multiplier (C_PV):    {receipt.convexity_valuation_multiplier:>10.2f}x")
    print(f"    Warranted M/B ((M/B)^*_PV):     {receipt.warranted_market_to_book:>10.2f}x")
    print(f"    Valuation Mispricing Gap:       {receipt.valuation_mispricing_gap_pct:>+10.2%}")
    print(f"    Learning Impulse (PVLI_t):      {receipt.pastor_veronesi_learning_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Learning Regime & Valuation Alpha Projections:")
    print(f"    Pástor-Veronesi Regime:         {receipt.regime}")
    print(f"    Convex Learning Leader:         {lead_str}")
    print(f"    Uncertainty Bubble Trap:        {trap_str}")
    print(f"    Expected Learning Alpha:        {receipt.expected_learning_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def lrr_command(args: argparse.Namespace) -> None:
    """CLI handler for Bansal & Yaron (2004) Long-Run Risks (LRR) Pricing Engine."""
    import json
    from src.analytics.long_run_risks import evaluate_long_run_risks_profile

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    bx = getattr(args, "cashflow_growth_beta", None)
    if bx is not None:
        bx = float(bx)
    bsig = getattr(args, "uncertainty_shock_beta", None)
    if bsig is not None:
        bsig = float(bsig)
    rho = getattr(args, "growth_persistence", None)
    if rho is not None:
        rho = float(rho)
    ies = getattr(args, "ies", None)
    if ies is not None:
        ies = float(ies)
    rra = getattr(args, "risk_aversion", None)
    if rra is not None:
        rra = float(rra)

    try:
        receipt = evaluate_long_run_risks_profile(
            ticker=ticker,
            cashflow_growth_beta=bx,
            uncertainty_shock_beta=bsig,
            growth_persistence_rho=rho,
            intertemporal_elasticity_ies=ies,
            relative_risk_aversion=rra,
        )
    except Exception as ex:
        print(f"\nError: Long-Run Risks evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (HIGH LRR CASH-FLOW GROWTH LEADER)" if receipt.is_high_lrr_growth_premium_leader else "NO"
    hedge_str = "YES (MACRO UNCERTAINTY SAFE-HAVEN HEDGE)" if receipt.is_macro_uncertainty_safe_haven else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Bansal & Yaron (2004) Long-Run Risks (LRR) Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Cash-Flow Betas & Epstein-Zin Preference Inputs:")
    print(f"    Cash-Flow Growth Beta (beta_x): {receipt.cashflow_growth_beta:>+10.2f}")
    print(f"    Uncertainty Shock Beta (beta_s):{receipt.uncertainty_shock_beta:>+10.2f}")
    print(f"    Growth Persistence (rho_x):     {receipt.growth_persistence_rho:>10.3f}")
    print(f"    Epstein-Zin IES (psi_IES):      {receipt.intertemporal_elasticity_ies:>10.2f}")
    print(f"    Relative Risk Aversion (gamma): {receipt.relative_risk_aversion:>10.2f}")
    print("-" * 80)
    print("  Bansal-Yaron Long-Run Risks Inferences:")
    print(f"    Early Resolution Pref (Theta):  {receipt.early_resolution_preference_theta:>+10.2f}")
    print(f"    Wealth-Growth Sensitivity (A_x):{receipt.wealth_growth_sensitivity_ax:>+10.2f}")
    print(f"    Persistent Growth Premium:      {receipt.persistent_growth_premium_pct:>+10.2f}% / yr")
    print(f"    Uncertainty Volatility Premium: {receipt.uncertainty_volatility_premium_pct:>+10.2f}% / yr")
    print(f"    Bansal-Yaron Impulse (LRRI_t):  {receipt.bansal_yaron_lrr_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Long-Run Risks Regime & Alpha Projections:")
    print(f"    Long-Run Risks Regime:          {receipt.regime}")
    print(f"    High LRR Growth Leader:         {lead_str}")
    print(f"    Macro Uncertainty Safe Haven:   {hedge_str}")
    print(f"    Expected LRR Risk Premium:      {receipt.expected_lrr_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def reversibility_command(args: argparse.Namespace) -> None:
    """CLI handler for Lu Zhang (2005) Costly Reversibility of Capital & Value Beta Engine."""
    import json
    from src.analytics.costly_reversibility import evaluate_costly_reversibility_profile

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    bm = getattr(args, "book_to_market", None)
    if bm is not None:
        bm = float(bm)
    asym = getattr(args, "cost_asymmetry", None)
    if asym is not None:
        asym = float(asym)
    fk = getattr(args, "fixed_capital_intensity", None)
    if fk is not None:
        fk = float(fk)
    macro = getattr(args, "macro_state_zscore", None)
    if macro is not None:
        macro = float(macro)

    try:
        receipt = evaluate_costly_reversibility_profile(
            ticker=ticker,
            book_to_market_ratio=bm,
            downward_upward_cost_asymmetry=asym,
            fixed_capital_intensity=fk,
            macro_state_zscore=macro,
        )
    except Exception as ex:
        print(f"\nError: Costly Reversibility evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (COMPENSATED IRREVERSIBLE VALUE LEADER)" if receipt.is_compensated_irreversible_value_leader else "NO"
    trap_str = "YES (STRANDED CAPITAL RECESSION TRAP)" if receipt.is_stranded_capital_recession_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Lu Zhang (2005) Costly Reversibility & Value Beta Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Physical Capital Adjustment & Macroeconomic Inputs:")
    print(f"    Book-to-Market Ratio (B/M):     {receipt.book_to_market_ratio:>10.2f}x")
    print(f"    Adjustment Asymmetry (th-/th+): {receipt.downward_upward_cost_asymmetry:>10.2f}x")
    print(f"    Fixed Capital Intensity (f_K):  {receipt.fixed_capital_intensity:>10.2%}")
    print(f"    Macroeconomic State (S_macro):  {receipt.macro_state_zscore:>+10.2f} SD")
    print("-" * 80)
    print("  Lu Zhang Costly Reversibility Inferences:")
    print(f"    Capital Irreversibility (CII):  {receipt.capital_irreversibility_index:>10.2f}")
    print(f"    Disinvestment Friction (Phi):   {receipt.disinvestment_friction_mult:>10.2f}x")
    print(f"    Countercyclical Value Beta:     {receipt.countercyclical_value_beta:>10.2f}")
    print(f"    Lu Zhang Value Impulse (LZVI):  {receipt.lu_zhang_value_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Costly Reversibility Regime & Alpha Projections:")
    print(f"    Costly Reversibility Regime:    {receipt.regime}")
    print(f"    Compensated Value Leader:       {lead_str}")
    print(f"    Stranded Capital Trap:          {trap_str}")
    print(f"    Expected Reversibility Alpha:   {receipt.expected_reversibility_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def cochrane_command(args: argparse.Namespace) -> None:
    """CLI handler for Campbell-Shiller & Cochrane (2008, 2011) Discount-Rate Decomposition Engine."""
    import json
    from src.analytics.campbell_shiller_cochrane import (
        evaluate_campbell_shiller_cochrane_profile,
    )

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    dp = getattr(args, "log_dividend_price", None)
    if dp is not None:
        dp = float(dp)
    dp_bar = getattr(args, "mean_log_dividend_price", None)
    if dp_bar is not None:
        dp_bar = float(dp_bar)
    phi = getattr(args, "valuation_persistence", None)
    if phi is not None:
        phi = float(phi)
    br1 = getattr(args, "return_slope", None)
    if br1 is not None:
        br1 = float(br1)
    bd1 = getattr(args, "cashflow_slope", None)
    if bd1 is not None:
        bd1 = float(bd1)

    try:
        receipt = evaluate_campbell_shiller_cochrane_profile(
            ticker=ticker,
            log_dividend_price_ratio=dp,
            mean_log_dividend_price=dp_bar,
            valuation_persistence_phi=phi,
            one_period_return_slope=br1,
            cashflow_growth_forecast_slope=bd1,
        )
    except Exception as ex:
        print(f"\nError: Campbell-Shiller Cochrane evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    opp_str = "YES (DISCOUNT-RATE MEAN-REVERSION OPPORTUNITY)" if receipt.is_discount_rate_opportunity else "NO"
    trap_str = "YES (COMPRESSED DISCOUNT-RATE TRAP)" if receipt.is_compressed_discount_rate_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Campbell-Shiller & Cochrane (2008, 2011) Decomposition")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Valuation & Present-Value Identity Inputs:")
    print(f"    Log Dividend-Price (dp_t):      {receipt.log_dividend_price_ratio:>10.2f}")
    print(f"    Mean Log Yield (bar{{dp}}):       {receipt.mean_log_dividend_price:>10.2f}")
    print(f"    Yield Deviation (dp - bar{{dp}}): {receipt.yield_deviation:>+10.2f}")
    print(f"    Valuation Persistence (phi):    {receipt.valuation_persistence_phi:>10.3f}")
    print(f"    Campbell-Shiller rho:           {receipt.campbell_shiller_rho:>10.3f}")
    print(f"    Return Forecast Slope (b_r1):   {receipt.one_period_return_slope:>+10.4f}")
    print(f"    Cash-Flow Slope (b_d1):         {receipt.cashflow_growth_forecast_slope:>+10.4f}")
    print("-" * 80)
    print("  Cochrane Present-Value Variance Decomposition:")
    print(f"    Discount-Rate Share (S_DR):     {receipt.discount_rate_variance_share:>10.1%}")
    print(f"    Cash-Flow Share (S_CF):         {receipt.cashflow_variance_share:>10.1%}")
    print(f"    Cochrane Impulse (CSCI_t):      {receipt.cochrane_discount_rate_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Decomposition Regime & Return Projections:")
    print(f"    Present-Value Regime:           {receipt.regime}")
    print(f"    Discount-Rate Opportunity:      {opp_str}")
    print(f"    Compressed Discount-Rate Trap:  {trap_str}")
    print(f"    Expected Mean-Reversion Alpha:  {receipt.expected_discount_rate_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def stub_command(args: argparse.Namespace) -> None:
    """CLI handler for Lamont & Thaler (2003) Stub Value Arbitrage Engine."""
    import json
    from src.analytics.stub_value_arbitrage import evaluate_stub_value_arbitrage_profile

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    sub_ticker = getattr(args, "subsidiary_ticker", None)
    sub_price = getattr(args, "subsidiary_price", None)
    if sub_price is not None:
        sub_price = float(sub_price)
    ratio = getattr(args, "shares_per_parent", None)
    if ratio is not None:
        ratio = float(ratio)
    fee = getattr(args, "borrow_fee", None)
    if fee is not None:
        fee = float(fee)

    try:
        receipt = evaluate_stub_value_arbitrage_profile(
            ticker=ticker,
            subsidiary_ticker=sub_ticker,
            subsidiary_price=sub_price,
            shares_per_parent_ratio=ratio,
            annual_borrow_fee_pct=fee,
        )
    except Exception as ex:
        print(f"\nError: Stub Value Arbitrage evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    neg_str = "YES (FLAGRANT LOOP VIOLATION / SHORT SQUEEZE TRAP)" if receipt.is_negative_stub_violation else "NO"
    comp_str = "YES (COMPRESSED STUB CONVERGENCE OPPORTUNITY)" if receipt.is_compressed_stub_opportunity else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Lamont & Thaler (2003) Stub Value Arbitrage Engine")
    print("=" * 80)
    print(f"  Parent Security:              {receipt.parent_ticker}")
    print(f"  Latest Parent Price (P_p):    ${receipt.latest_parent_price:.2f}")
    print(f"  Carved Subsidiary:            {receipt.subsidiary_ticker}")
    print(f"  Subsidiary Price (P_sub):     ${receipt.subsidiary_price:.2f}")
    print("-" * 80)
    print("  Carve-Out Structure & Borrow Friction Inputs:")
    print(f"    Shares per Parent (alpha):      {receipt.shares_per_parent_ratio:>10.2f}x")
    print(f"    Implied Sub Value / Parent:    ${receipt.implied_subsidiary_value_per_share:>10.2f}")
    print(f"    Subsidiary Short Borrow Fee:    {receipt.annual_borrow_fee_pct:>10.2f}% / yr")
    print("-" * 80)
    print("  Lamont-Thaler & Mitchell-Pulvino-Stafford Inferences:")
    print(f"    Implied Stub Value (S_stub):   ${receipt.implied_stub_value:>10.2f}")
    print(f"    Stub Fraction of Parent:        {receipt.stub_fraction_of_parent:>+10.2%}")
    print(f"    Short-Sale Friction Multiplier: {receipt.short_sale_friction_multiplier:>10.2f}x")
    print(f"    Arbitrage Impulse (LTAI_t):     {receipt.lamont_thaler_arbitrage_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Arbitrage Regime & Convergence Projections:")
    print(f"    Stub Arbitrage Regime:          {receipt.regime}")
    print(f"    Negative Stub Violation:        {neg_str}")
    print(f"    Compressed Stub Opportunity:    {comp_str}")
    print(f"    Expected Convergence Alpha:     {receipt.expected_convergence_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def liquidity_spiral_command(args: argparse.Namespace) -> None:
    """CLI handler for Brunnermeier & Pedersen (2009) Liquidity Spiral Engine."""
    import json
    from src.analytics.liquidity_spiral import evaluate_liquidity_spiral_profile

    try:
        ticker = validate_ticker(args.ticker)
    except ValueError as e:
        print(f"\nError: {e}\n")
        return

    mt = getattr(args, "margin_haircut", None)
    if mt is not None:
        mt = float(mt)
    m0 = getattr(args, "baseline_margin", None)
    if m0 is not None:
        m0 = float(m0)
    buf = getattr(args, "funding_buffer", None)
    if buf is not None:
        buf = float(buf)
    vol = getattr(args, "volatility", None)
    if vol is not None:
        vol = float(vol)
    vol0 = getattr(args, "baseline_volatility", None)
    if vol0 is not None:
        vol0 = float(vol0)

    try:
        receipt = evaluate_liquidity_spiral_profile(
            ticker=ticker,
            current_margin_haircut=mt,
            baseline_margin_haircut=m0,
            funding_margin_buffer=buf,
            annualized_volatility=vol,
            baseline_volatility=vol0,
        )
    except Exception as ex:
        print(f"\nError: Liquidity Spiral evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    spiral_str = "YES (DESTABILIZING LIQUIDITY SPIRAL FIRE-SALE TRAP)" if receipt.is_fire_sale_spiral_trap else "NO"
    haven_str = "YES (ROBUST FUNDING LIQUIDITY SAFE HAVEN)" if receipt.is_funding_liquidity_safe_haven else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Brunnermeier & Pedersen (2009) Liquidity Spiral Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price (P_t):           ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Market Liquidity & Margin Funding Inputs:")
    print(f"    Current Margin Haircut (m_t):   {receipt.current_margin_haircut:>10.2%}")
    print(f"    Baseline Margin (m_0):          {receipt.baseline_margin_haircut:>10.2%}")
    print(f"    Funding Margin Buffer (B_fund): {receipt.funding_margin_buffer:>+10.2%}")
    print(f"    Current Volatility (sigma_t):   {receipt.annualized_volatility:>10.2%}")
    print(f"    Baseline Volatility (sigma_0):  {receipt.baseline_volatility:>10.2%}")
    print("-" * 80)
    print("  Brunnermeier-Pedersen Fragility & Spiral Inferences:")
    print(f"    Margin Tightness (kappa):       {receipt.margin_tightness_ratio:>10.2f}x")
    print(f"    Funding Fragility Score:        {receipt.funding_fragility_score:>10.2f}")
    print(f"    Liquidity Spiral Multiplier:    {receipt.liquidity_spiral_multiplier:>10.2f}x")
    print(f"    Spiral Impulse (BPFI_t):        {receipt.brunnermeier_pedersen_impulse:>+10.4f} [-2.5..+2.5]")
    print("-" * 80)
    print("  Liquidity Spiral Regime & Alpha Projections:")
    print(f"    Liquidity Spiral Regime:        {receipt.regime}")
    print(f"    Fire-Sale Spiral Trap:          {spiral_str}")
    print(f"    Funding Safe Haven:             {haven_str}")
    print(f"    Expected Liquidity Alpha:       {receipt.expected_liquidity_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
