"""Forensic accounting, solvency, and behavioral finance CLI commands for NextOmni Stock."""

import argparse


def beneish_command(args: argparse.Namespace) -> None:
    """Evaluate Messod D. Beneish (1999) Forensic Accounting M-Score & Manipulation Risk."""
    import json
    from src.analytics.beneish_mscore import evaluate_beneish_mscore_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    dsri = getattr(args, "dsri", None)
    if dsri is not None:
        dsri = float(dsri)
    gmi = getattr(args, "gmi", None)
    if gmi is not None:
        gmi = float(gmi)
    aqi = getattr(args, "aqi", None)
    if aqi is not None:
        aqi = float(aqi)
    sgi = getattr(args, "sgi", None)
    if sgi is not None:
        sgi = float(sgi)
    depi = getattr(args, "depi", None)
    if depi is not None:
        depi = float(depi)
    sgai = getattr(args, "sgai", None)
    if sgai is not None:
        sgai = float(sgai)
    lvgi = getattr(args, "lvgi", None)
    if lvgi is not None:
        lvgi = float(lvgi)
    tata = getattr(args, "tata", None)
    if tata is not None:
        tata = float(tata)

    try:
        receipt = evaluate_beneish_mscore_profile(
            ticker=ticker,
            dsri=dsri,
            gmi=gmi,
            aqi=aqi,
            sgi=sgi,
            depi=depi,
            sgai=sgai,
            lvgi=lvgi,
            tata=tata,
        )
    except Exception as ex:
        print(f"\nError: Beneish M-Score evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    fraud_str = (
        "YES (HIGH MANIPULATION / FRAUD PROBABILITY)"
        if receipt.is_manipulator_risk
        else "NO"
    )
    clean_str = (
        "YES (PRISTINE UNMANIPULATED FINANCIALS)"
        if receipt.is_clean_profile
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Messod D. Beneish (1999) Forensic Accounting M-Score")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Beneish 8-Variable Forensic Covariates:")
    print(f"    Days' Sales in Receivables: {receipt.dsri:>8.2f} (DSRI: Revenue acceleration)")
    print(f"    Gross Margin Index:         {receipt.gmi:>8.2f} (GMI: Margin deterioration)")
    print(f"    Asset Quality Index:        {receipt.aqi:>8.2f} (AQI: Expense capitalization)")
    print(f"    Sales Growth Index:         {receipt.sgi:>8.2f} (SGI: Deceleration pressure)")
    print(f"    Depreciation Index:         {receipt.depi:>8.2f} (DEPI: Asset life extension)")
    print(f"    SG&A Expense Index:         {receipt.sgai:>8.2f} (SGAI: Operational inefficiency)")
    print(f"    Leverage Index:             {receipt.lvgi:>8.2f} (LVGI: Debt covenant pressure)")
    print(f"    Total Accruals to Assets:   {receipt.tata:>+8.3f} (TATA: Sloan paper profits)")
    print("-" * 80)
    print("  Forensic Model Inferences & Manipulation Probabilities:")
    print(f"    Beneish M-Score:            {receipt.m_score:>+8.2f} (Cutoff: > -1.78)")
    print(f"    Manipulation Probability:   {receipt.manipulation_probability_pct:>8.1f}% (Phi(M))")
    print(f"    Manipulator Red Flag:       {fraud_str}")
    print(f"    Clean Financial Profile:    {clean_str}")
    print(f"    Expected Forensic Alpha:    {receipt.expected_forensic_alpha_pct:>+8.2f}% / year")
    print(f"    Forensic Regime:            {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def fscore_command(args: argparse.Namespace) -> None:
    """Evaluate Joseph D. Piotroski (2000) 9-Point Fundamental Accounting F-Score."""
    import json
    from src.analytics.piotroski_fscore import evaluate_piotroski_fscore_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    ni = getattr(args, "net_income", None)
    if ni is not None:
        ni = float(ni)
    cfo = getattr(args, "operating_cash_flow", None)
    if cfo is None:
        cfo = getattr(args, "cash_flow", None)
    if cfo is not None:
        cfo = float(cfo)
    assets = getattr(args, "total_assets", None)
    if assets is not None:
        assets = float(assets)
    roa = getattr(args, "roa", None)
    if roa is not None:
        roa = float(roa)
    d_roa = getattr(args, "delta_roa", None)
    if d_roa is not None:
        d_roa = float(d_roa)
    d_debt = getattr(args, "delta_debt", None)
    if d_debt is not None:
        d_debt = float(d_debt)
    d_liq = getattr(args, "delta_current_ratio", None)
    if d_liq is not None:
        d_liq = float(d_liq)
    dilut = getattr(args, "shares_dilution", None)
    if dilut is not None:
        dilut = float(dilut)
    d_margin = getattr(args, "delta_gross_margin", None)
    if d_margin is not None:
        d_margin = float(d_margin)
    d_turnover = getattr(args, "delta_asset_turnover", None)
    if d_turnover is not None:
        d_turnover = float(d_turnover)

    try:
        receipt = evaluate_piotroski_fscore_profile(
            ticker=ticker,
            net_income=ni,
            operating_cash_flow=cfo,
            total_assets=assets,
            return_on_assets_pct=roa,
            delta_roa_pct=d_roa,
            delta_long_term_debt=d_debt,
            delta_current_ratio=d_liq,
            shares_dilution_pct=dilut,
            delta_gross_margin_pct=d_margin,
            delta_asset_turnover=d_turnover,
        )
    except Exception as ex:
        print(f"\nError: Piotroski F-Score evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    compounder_str = (
        "YES (HIGH CONVICTION FUNDAMENTAL COMPOUNDER)"
        if receipt.is_strong_compounder
        else "NO"
    )
    trap_str = (
        "YES (HIGH RISK VALUE TRAP / DISTRESS)"
        if receipt.is_value_trap
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Joseph D. Piotroski (2000) Fundamental F-Score Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Aggregate Piotroski F-Score:  {receipt.f_score} / 9 Points ({receipt.regime})")
    print("  Fundamental Subscore Breakdown:")
    print(f"    1. Profitability Signals:   {receipt.profitability_points} / 4 Points")
    print(f"       - Return on Assets > 0:       {'PASS [1]' if receipt.f_roa else 'FAIL [0]'} (ROA: {receipt.return_on_assets_pct:+.1f}%)")
    print(f"       - Cash Flow from Ops > 0:     {'PASS [1]' if receipt.f_cfo else 'FAIL [0]'} (CFO: ${receipt.operating_cash_flow:,.0f})")
    print(f"       - Improving ROA (ΔROA > 0):   {'PASS [1]' if receipt.f_delta_roa else 'FAIL [0]'} (ΔROA: {receipt.delta_roa_pct:+.1f}%)")
    print(f"       - Accrual Quality (CFO > NI): {'PASS [1]' if receipt.f_accrual else 'FAIL [0]'} (Net Income: ${receipt.net_income:,.0f})")
    print(f"    2. Leverage & Liquidity:    {receipt.leverage_liquidity_points} / 3 Points")
    print(f"       - De-leveraging (ΔDebt <= 0): {'PASS [1]' if receipt.f_delta_leverage else 'FAIL [0]'}")
    print(f"       - Expanding Liquidity (ΔCR):  {'PASS [1]' if receipt.f_delta_liquidity else 'FAIL [0]'}")
    print(f"       - Zero Share Dilution:        {'PASS [1]' if receipt.f_no_dilution else 'FAIL [0]'}")
    print(f"    3. Operating Efficiency:    {receipt.operating_efficiency_points} / 2 Points")
    print(f"       - Expanding Margin (ΔMargin): {'PASS [1]' if receipt.f_delta_margin else 'FAIL [0]'}")
    print(f"       - Higher Turnover (ΔTurnover):{'PASS [1]' if receipt.f_delta_turnover else 'FAIL [0]'}")
    print("-" * 80)
    print("  Valuation Health & Alpha Spread Dynamics:")
    print(f"    Strong Compounder Quality:  {compounder_str}")
    print(f"    Vulnerable Value Trap Trap: {trap_str}")
    print(f"    Expected Fundamental Alpha: {receipt.expected_fundamental_alpha_pct:>+8.2f}% / year")
    print(f"    Fundamental Health Regime:  {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def diffusion_command(args: argparse.Namespace) -> None:
    """Evaluate Hong & Stein (1999) / Chordia & Shivakumar (2002) Gradual Information Diffusion."""
    import json
    from src.analytics.gradual_diffusion import evaluate_gradual_diffusion_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    coverage = getattr(args, "analyst_coverage", None)
    if coverage is not None:
        coverage = int(coverage)

    try:
        receipt = evaluate_gradual_diffusion_profile(
            ticker=ticker,
            analyst_coverage=coverage,
        )
    except Exception as ex:
        print(f"\nError: Hong-Stein Diffusion evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    underreaction_str = (
        "YES (HIGH CONVICTION CONTINUATION MOMENTUM)"
        if receipt.is_early_underreaction
        else "NO"
    )
    overreaction_str = (
        "YES (HIGH REVERSAL / CROWDING CRASH RISK)"
        if receipt.is_crowded_overreaction
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hong & Stein (1999) Gradual Information Diffusion Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Cumulative Momentum:          {receipt.cumulative_momentum_pct:>+8.2f}% (Annual Volatility: {receipt.annualized_volatility_pct:.1f}%)")
    print(f"  Daily Turnover Ratio:         {receipt.turnover_ratio_pct:.2f}%")
    print(f"  Information Diffusion (IDV):  {receipt.information_diffusion_velocity:.2f} / 1.00 (Speed of news permeation)")
    print(f"  Trend Maturity Index (TMI):   {receipt.trend_maturity_index:.2f} / 1.00 (Speculative exhaustion)")
    print(f"  Momentum Crowding Risk (MCR): {receipt.momentum_crowding_risk_pct:.1f}%")
    print("-" * 80)
    print("  Behavioral Regime & Alpha Dynamics:")
    print(f"    Behavioral Regime:          {receipt.regime}")
    print(f"    Early Underreaction Phase:  {underreaction_str}")
    print(f"    Crowded Overreaction Peak:  {overreaction_str}")
    print(f"    Expected Hong-Stein Alpha:  {receipt.expected_hong_stein_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def contrarian_command(args: argparse.Namespace) -> None:
    """Evaluate Josef Lakonishok, Andrei Shleifer & Robert W. Vishny (1994) Contrarian Investment."""
    import json
    from src.analytics.contrarian_extrapolation import evaluate_contrarian_extrapolation_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    sg = getattr(args, "sales_growth", None)
    if sg is not None:
        sg = float(sg)
    eg = getattr(args, "earnings_growth", None)
    if eg is not None:
        eg = float(eg)
    pe = getattr(args, "pe", None)
    if pe is not None:
        pe = float(pe)
    pcf = getattr(args, "pcf", None)
    if pcf is not None:
        pcf = float(pcf)
    pb = getattr(args, "pb", None)
    if pb is not None:
        pb = float(pb)

    try:
        receipt = evaluate_contrarian_extrapolation_profile(
            ticker=ticker,
            sales_growth_3yr_pct=sg,
            earnings_growth_3yr_pct=eg,
            price_to_earnings=pe,
            price_to_cash_flow=pcf,
            price_to_book=pb,
        )
    except Exception as ex:
        print(f"\nError: LSV Contrarian evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    contrarian_str = (
        "YES (HIGH CONVICTION CONTRARIAN VALUE BUY)"
        if receipt.is_contrarian_value
        else "NO"
    )
    glamour_str = (
        "YES (VULNERABLE GLAMOUR OVERPRICING TRAP)"
        if receipt.is_glamour_trap
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Lakonishok, Shleifer & Vishny (1994) Contrarian Investment Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Sales Growth (3-Yr Ann):      {receipt.sales_growth_3yr_pct:>+8.2f}%")
    print(f"  Earnings Growth (3-Yr Ann):   {receipt.earnings_growth_3yr_pct:>+8.2f}%")
    print(f"  Trailing 1-Yr Momentum:       {receipt.trailing_momentum_pct:>+8.2f}%")
    print(f"  Valuation Multiples:          P/E: {receipt.price_to_earnings:.1f} | P/CF: {receipt.price_to_cash_flow:.1f} | P/B: {receipt.price_to_book:.1f}")
    print("-" * 80)
    print(f"  Naive Extrapolation (NEI):    {receipt.naive_extrapolation_index:.2f} / 1.00 (Degree of past growth extrapolation)")
    print(f"  Valuation Multiple (VMC):     {receipt.valuation_multiple_composite:.2f} / 1.00 (Normalized multiple composite)")
    print(f"  Expectation Discrepancy (ED): {receipt.expectation_discrepancy:>+8.2f} (VMC - NEI)")
    print("-" * 80)
    print("  Contrarian Regime & Alpha Dynamics:")
    print(f"    Behavioral Regime:          {receipt.regime}")
    print(f"    Contrarian Value Pick:      {contrarian_str}")
    print(f"    Vulnerable Glamour Trap:    {glamour_str}")
    print(f"    Expected LSV Alpha Spread:  {receipt.expected_contrarian_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def dhs_command(args: argparse.Namespace) -> None:
    """Evaluate Daniel, Hirshleifer & Subrahmanyam (1998) Overconfidence & Self-Attribution."""
    import json
    from src.analytics.dhs_overconfidence import evaluate_dhs_overconfidence_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    surprise = getattr(args, "earnings_surprise", None)
    if surprise is not None:
        surprise = float(surprise)
    dispersion = getattr(args, "dispersion", None)
    if dispersion is not None:
        dispersion = float(dispersion)

    try:
        receipt = evaluate_dhs_overconfidence_profile(
            ticker=ticker,
            earnings_surprise_pct=surprise,
            analyst_dispersion_pct=dispersion,
        )
    except Exception as ex:
        print(f"\nError: DHS Overconfidence evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    accel_str = (
        "YES (CONFIRMATORY PUBLIC NEWS AMPLIFICATION)"
        if receipt.is_attribution_accelerating
        else "NO"
    )
    fragile_str = (
        "YES (CONTRADICTORY PUBLIC NEWS CRASH HAZARD)"
        if receipt.is_contradiction_fragile
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Daniel, Hirshleifer & Subrahmanyam (1998) DHS Behavioral Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Trailing Momentum:            {receipt.trailing_momentum_pct:>+8.2f}% (Annual Volatility: {receipt.annualized_volatility_pct:.1f}%)")
    print(f"  Earnings Surprise:            {receipt.earnings_surprise_pct:>+8.2f}% (Analyst Dispersion: {receipt.analyst_dispersion_pct:.1f}%)")
    print(f"  Turnover Ratio:               {receipt.turnover_ratio_pct:.2f}%")
    print("-" * 80)
    print(f"  Overconfidence Intensity:     {receipt.overconfidence_intensity:.2f} / 1.00 (Private signal overestimation)")
    print(f"  Biased Self-Attribution (BAI):{receipt.biased_self_attribution_index:>+8.2f} (Confirmation > 0, Contradiction < 0)")
    print(f"  Reversal Crash Hazard:        {receipt.reversal_crash_hazard_pct:.1f}%")
    print("-" * 80)
    print("  Behavioral Life-Cycle & Alpha Dynamics:")
    print(f"    Life-Cycle Regime:          {receipt.regime}")
    print(f"    Self-Attribution Accelerating: {accel_str}")
    print(f"    Contradiction Fragility:       {fragile_str}")
    print(f"    Expected DHS Alpha Spread:  {receipt.expected_dhs_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def bsv_command(args: argparse.Namespace) -> None:
    """Evaluate Barberis, Shleifer & Vishny (1998) Dual-Heuristic Investor Sentiment."""
    import json
    from src.analytics.bsv_sentiment import evaluate_bsv_sentiment_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    surprise = getattr(args, "earnings_surprise", None)
    if surprise is not None:
        surprise = float(surprise)
    streak = getattr(args, "streak", None)
    if streak is not None:
        streak = int(streak)

    try:
        receipt = evaluate_bsv_sentiment_profile(
            ticker=ticker,
            latest_surprise_pct=surprise,
            consecutive_streak=streak,
        )
    except Exception as ex:
        print(f"\nError: BSV Sentiment evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    pead_str = (
        "YES (HIGH POST-EARNINGS UNDERREACTION DRIFT)"
        if receipt.is_conservatism_drift
        else "NO"
    )
    overreact_str = (
        "YES (SPECULATIVE STREAK OVERREACTION / REVERSAL)"
        if receipt.is_representativeness_peak
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Barberis, Shleifer & Vishny (1998) Dual-Heuristic Sentiment")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Trailing Momentum:            {receipt.trailing_momentum_pct:>+8.2f}% (Annual Volatility: {receipt.annualized_volatility_pct:.1f}%)")
    print(f"  Latest Earnings Surprise:     {receipt.latest_earnings_surprise_pct:>+8.2f}%")
    print(f"  Consecutive Streak Length:    {receipt.consecutive_streak_quarters} quarters")
    print("-" * 80)
    print(f"  Trending State Prob (pi_t):   {receipt.trending_state_probability:.2f} / 1.00 (Subjective belief in persistent trend)")
    print(f"  Conservatism Drift Index:     {receipt.conservatism_drift_index:.2f} / 1.00 (PEAD underreaction magnitude)")
    print(f"  Representativeness Score:     {receipt.representativeness_streak_score:.2f} / 1.00 (Streak over-extrapolation)")
    print("-" * 80)
    print("  Cognitive Bias Regime & Alpha Dynamics:")
    print(f"    Behavioral Regime:          {receipt.regime}")
    print(f"    Conservatism Underreaction: {pead_str}")
    print(f"    Representativeness Peak:    {overreact_str}")
    print(f"    Expected BSV Alpha Spread:  {receipt.expected_bsv_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def innovation_command(args: argparse.Namespace) -> None:
    """Evaluate Eberhart et al. (2004) / Cohen et al. (2013) Innovation Capital Misvaluation."""
    import json
    from src.analytics.innovation_capital import evaluate_innovation_capital_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    rd = getattr(args, "rd_expense", None)
    if rd is not None:
        rd = float(rd)
    rev = getattr(args, "revenues", None)
    if rev is not None:
        rev = float(rev)
    assets = getattr(args, "total_assets", None)
    if assets is not None:
        assets = float(assets)

    try:
        receipt = evaluate_innovation_capital_profile(
            ticker=ticker,
            current_rd_expense=rd,
            annual_revenues=rev,
            total_assets=assets,
        )
    except Exception as ex:
        print(f"\nError: Innovation Capital evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    innovator_str = (
        "YES (HIGH CONVICTION INTANGIBLE INNOVATION ALPHA)"
        if receipt.is_high_innovation_alpha
        else "NO"
    )
    laggard_str = (
        "YES (HIGH OBSOLESCENCE RISK / R&D DEFICIT)"
        if receipt.is_innovation_laggard
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Eberhart et al. (2004) / Cohen et al. (2013) Innovation Capital Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_capitalization:,.0f}")
    print("-" * 80)
    print(f"  Annual R&D Expenditure:       ${receipt.current_rd_expense:,.0f}")
    print(f"  Capitalized Knowledge Stock:  ${receipt.capitalized_knowledge_stock:,.0f} (Perpetual inventory, delta=20%)")
    print(f"  R&D-to-Market Ratio (RD/M):   {receipt.rd_to_market_pct:.2f}%")
    print(f"  R&D-to-Sales Intensity (RD/S):{receipt.rd_to_sales_pct:.2f}%")
    print(f"  Knowledge-to-Assets Ratio:    {receipt.knowledge_to_assets_pct:.2f}%")
    print("-" * 80)
    print(f"  Innovation Misvaluation Index:{receipt.innovation_misvaluation_index:.2f} / 1.00 (Unpriced intangible patent power)")
    print("  Asset Pricing Regime & Alpha Dynamics:")
    print(f"    Behavioral Regime:          {receipt.regime}")
    print(f"    High Conviction Innovator:  {innovator_str}")
    print(f"    Innovation-Starved Laggard: {laggard_str}")
    print(f"    Expected Innovation Alpha:  {receipt.expected_innovation_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def lifecycle_command(args: argparse.Namespace) -> None:
    """Evaluate Charles M. C. Lee & Bhaskaran Swaminathan (2000) Momentum Life Cycle."""
    import json
    from src.analytics.momentum_lifecycle import evaluate_momentum_lifecycle_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    turnover = getattr(args, "turnover", None)
    if turnover is not None:
        turnover = float(turnover)

    try:
        receipt = evaluate_momentum_lifecycle_profile(
            ticker=ticker,
            turnover_ratio_override=turnover,
        )
    except Exception as ex:
        print(f"\nError: Momentum Life Cycle evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    s1_str = "YES (STAGE 1 NEGLECTED WINNER - HIGH PERSISTENCE)" if receipt.is_neglected_winner else "NO"
    s2_str = "YES (STAGE 2 CROWDED WINNER - EXHAUSTION REVERSAL)" if receipt.is_crowded_winner else "NO"
    s3_str = "YES (STAGE 3 CAPITULATION LOSER - REBOUND BOUNCE)" if receipt.is_capitulation_loser else "NO"
    s4_str = "YES (STAGE 4 NEGLECTED ZOMBIE - PERSISTENT DECAY)" if receipt.is_neglected_loser else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Lee & Swaminathan (2000) Momentum Life-Cycle Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print(f"  Trailing 12-M Momentum:       {receipt.trailing_momentum_pct:>+8.2f}% (Annual Volatility: {receipt.annualized_volatility_pct:.1f}%)")
    print(f"  Daily Turnover Ratio:         {receipt.daily_turnover_ratio_pct:.2f}% (Shares Transacted Daily)")
    print(f"  Volume-Momentum Score (VMIS): {receipt.volume_momentum_interaction_score:>+8.2f} (Underreaction > 0, Crowding < 0)")
    print("-" * 80)
    print("  Momentum Life-Cycle Stage & Alpha Dynamics:")
    print(f"    Life-Cycle Stage:           {receipt.regime}")
    print(f"    Stage 1 Neglected Winner:   {s1_str}")
    print(f"    Stage 2 Crowded Winner:     {s2_str}")
    print(f"    Stage 3 Capitulation Loser: {s3_str}")
    print(f"    Stage 4 Neglected Zombie:   {s4_str}")
    print(f"    Expected MLC Alpha Spread:  {receipt.expected_mlc_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def altman_command(args: argparse.Namespace) -> None:
    """Evaluate Edward I. Altman (1968, 2000) Z-Score and James A. Ohlson (1980) O-Score Solvency."""
    import json
    from src.analytics.altman_zscore import evaluate_solvency_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    assets = getattr(args, "total_assets", None)
    if assets is not None:
        assets = float(assets)
    liab = getattr(args, "total_liabilities", None)
    if liab is not None:
        liab = float(liab)
    wc = getattr(args, "working_capital", None)
    if wc is not None:
        wc = float(wc)
    re = getattr(args, "retained_earnings", None)
    if re is not None:
        re = float(re)
    ebit = getattr(args, "ebit", None)
    if ebit is not None:
        ebit = float(ebit)
    sales = getattr(args, "sales", None)
    if sales is not None:
        sales = float(sales)
    mcap = getattr(args, "market_cap", None)
    if mcap is not None:
        mcap = float(mcap)
    ca = getattr(args, "current_assets", None)
    if ca is not None:
        ca = float(ca)
    cl = getattr(args, "current_liabilities", None)
    if cl is not None:
        cl = float(cl)
    ni = getattr(args, "net_income", None)
    if ni is not None:
        ni = float(ni)
    ffo = getattr(args, "funds_from_operations", None)
    if ffo is not None:
        ffo = float(ffo)

    try:
        receipt = evaluate_solvency_profile(
            ticker=ticker,
            total_assets=assets,
            total_liabilities=liab,
            working_capital=wc,
            retained_earnings=re,
            ebit=ebit,
            sales=sales,
            market_cap=mcap,
            current_assets=ca,
            current_liabilities=cl,
            net_income=ni,
            funds_from_operations=ffo,
        )
    except Exception as ex:
        print(f"\nError: Altman Z-Score & Ohlson O-Score evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    safe_str = "YES (Z > 2.99 - MINIMAL DEFAULT HAZARD)" if receipt.is_safe_zone else "NO"
    grey_str = "YES (1.81 <= Z <= 2.99 - MONITOR BALANCE SHEET)" if receipt.is_grey_zone else "NO"
    distress_str = "YES (Z < 1.81 - ACUTE INSOLVENCY TRAP HAZARD)" if receipt.is_distress_zone else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Altman (1968, 2000) Z-Score & Ohlson (1980) O-Score Solvency Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Altman Multi-Discriminant Factors:")
    print(f"    X1 (Working Capital / Assets):  {receipt.x1_working_capital_to_assets:>+8.4f}")
    print(f"    X2 (Retained Earnings / Assets):{receipt.x2_retained_earnings_to_assets:>+8.4f}")
    print(f"    X3 (EBIT / Total Assets):       {receipt.x3_ebit_to_assets:>+8.4f}")
    print(f"    X4 (Market Equity / Liab):      {receipt.x4_market_equity_to_liabilities:>8.4f}")
    print(f"    X5 (Sales / Total Assets):      {receipt.x5_sales_to_assets:>8.4f}")
    print("-" * 80)
    print("  Solvency & Bankruptcy Hazard Inferences:")
    print(f"    Altman Manufacturing Z-Score:   {receipt.altman_z_score:>8.2f} (Safe > 2.99, Distress < 1.81)")
    print(f"    Altman Non-Mfg Z''-Score:       {receipt.altman_z_double_prime:>8.2f} (Safe > 2.60, Distress < 1.10)")
    print(f"    Ohlson O-Score Index:           {receipt.ohlson_o_score:>+8.2f}")
    print(f"    Implied 2-Yr Default Prob:      {receipt.default_probability_pct:>8.1f}% (P(Default))")
    print(f"    Safe Zone Classification:       {safe_str}")
    print(f"    Grey Zone Classification:       {grey_str}")
    print(f"    Distress Zone Classification:   {distress_str}")
    print("-" * 80)
    print("  Structural Solvency Regime & Alpha Dynamics:")
    print(f"    Solvency Regime:                {receipt.regime}")
    print(f"    Expected Solvency Alpha Spread: {receipt.expected_solvency_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def vme_command(args: argparse.Namespace) -> None:
    """Evaluate Asness, Moskowitz & Pedersen (2013) 'Value and Momentum Everywhere' (VME)."""
    import json
    from src.analytics.vme_unified import evaluate_vme_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    bm = getattr(args, "book_to_market", None)
    if bm is not None:
        bm = float(bm)
    ep = getattr(args, "earnings_yield", None)
    if ep is not None:
        ep = float(ep)
    corr = getattr(args, "correlation", None)
    if corr is not None:
        corr = float(corr)

    try:
        receipt = evaluate_vme_profile(
            ticker=ticker,
            book_to_market=bm,
            earnings_yield_pct=ep,
            value_momentum_correlation=corr,
        )
    except Exception as ex:
        print(f"\nError: Value and Momentum Everywhere (VME) evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    comp_str = "YES (TWIN-ENGINE VALUE + MOMENTUM COMPOUNDER)" if receipt.is_twin_engine_compounder else "NO"
    trap_str = "YES (EXPENSIVE + CRASHING HEADWIND TRAP)" if receipt.is_dual_headwind_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Asness, Moskowitz & Pedersen (2013) VME Unified Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Value & Momentum Raw Covariates:")
    print(f"    Book-to-Market Ratio (B/M):     {receipt.book_to_market:>8.4f}")
    print(f"    Earnings Yield (E/P):           {receipt.earnings_yield_pct:>8.2f}%")
    print(f"    12-2 Skip-Month Momentum:       {receipt.momentum_12_2_pct:>+8.2f}% (1-M Skipped: {receipt.short_term_1m_pct:+.2f}%)")
    print(f"    Annualized Volatility:          {receipt.annualized_volatility_pct:>8.2f}%")
    print("-" * 80)
    print("  Standardized Style Z-Scores & Negative Covariance Engine:")
    print(f"    Standardized Value Z-Score:     {receipt.value_z_score:>+8.2f}")
    print(f"    Standardized Momentum Z-Score:  {receipt.momentum_z_score:>+8.2f}")
    print(f"    Value-Momentum Correlation:     {receipt.value_momentum_correlation:>+8.2f} (Asness Benchmark ~ -0.52)")
    print(f"    Unified 50/50 VME Combo Score:  {receipt.vme_combo_z_score:>+8.2f}")
    print(f"    Diversification Benefit Ratio:  {receipt.diversification_benefit_ratio:>8.2f}x (sqrt(2 / (1 + rho)))")
    print(f"    Implied VME Portfolio Sharpe:   {receipt.implied_vme_sharpe:>8.2f}")
    print("-" * 80)
    print("  VME Regime & Alpha Dynamics:")
    print(f"    VME Portfolio Regime:           {receipt.regime}")
    print(f"    Twin-Engine Compounder:         {comp_str}")
    print(f"    Dual-Factor Headwind Trap:      {trap_str}")
    print(f"    Expected VME Alpha Spread:      {receipt.expected_vme_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
