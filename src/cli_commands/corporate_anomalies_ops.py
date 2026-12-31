"""Corporate finance, earnings, and governance anomaly CLI commands for NextOmni Stock."""

import argparse


def pead_command(args: argparse.Namespace) -> None:
    """Evaluate Victor L. Bernard & Jacob K. Thomas (1989, 1990) PEAD & SUE Autocorrelation."""
    import json
    from src.analytics.pead_sue import evaluate_pead_sue_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    cur_eps = getattr(args, "current_eps", None)
    if cur_eps is not None:
        cur_eps = float(cur_eps)
    yr_eps = getattr(args, "year_ago_eps", None)
    if yr_eps is not None:
        yr_eps = float(yr_eps)
    std_eps = getattr(args, "surprise_std", None)
    if std_eps is not None:
        std_eps = float(std_eps)
    days = getattr(args, "days_since", None)
    if days is not None:
        days = int(days)

    try:
        receipt = evaluate_pead_sue_profile(
            ticker=ticker,
            current_eps=cur_eps,
            year_ago_eps=yr_eps,
            surprise_std_eps=std_eps,
            days_since_announcement=days,
        )
    except Exception as ex:
        print(f"\nError: PEAD & SUE evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    pos_str = "YES (ACTIVE 60-SESSION UPWARD PEAD)" if receipt.is_active_positive_drift else "NO"
    neg_str = "YES (ACTIVE 60-SESSION DOWNWARD SLUMP)" if receipt.is_active_negative_slump else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Bernard & Thomas (1989, 1990) PEAD & SUE Autocorrelation Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Quarterly Earnings & Surprise Standardization:")
    print(f"    Current Quarter EPS (t):        ${receipt.current_eps:>8.4f}")
    print(f"    Year-Ago Quarter EPS (t-4):     ${receipt.year_ago_eps:>8.4f}")
    print(f"    Seasonal Drift Mean (mu):       ${receipt.drift_mean_eps:>+8.4f}")
    print(f"    Surprise Volatility (sigma):    ${receipt.surprise_std_eps:>8.4f}")
    print(f"    Standardized Unexpected (SUE):  {receipt.sue_score:>+8.2f} (Decile Rank: {receipt.sue_decile} / 10)")
    print(f"    Sessions Since Announcement:    {receipt.days_since_announcement:>8d} trading days")
    print("-" * 80)
    print("  Bernard-Thomas AR(4) Seasonal Autocorrelation & Drift Dynamics:")
    print(f"    Predicted Next-Quarter SUE:     {receipt.predicted_next_quarter_sue:>+8.2f} (phi_1 = +0.34 persistence)")
    print(f"    Predicted Lag-4 Seasonal SUE:   {receipt.predicted_lag4_reversal_sue:>+8.2f} (phi_4 = -0.24 reversal)")
    print(f"    Initial 60-Day Drift Potential: {receipt.initial_60d_drift_pct:>+8.2f}%")
    print(f"    Remaining 60-Day Drift (CAR):   {receipt.remaining_drift_pct:>+8.2f}%")
    print("-" * 80)
    print("  PEAD Regime & Alpha Projections:")
    print(f"    PEAD Lifecycle Regime:          {receipt.regime}")
    print(f"    Active Positive Drift:          {pos_str}")
    print(f"    Active Negative Slump:          {neg_str}")
    print(f"    Expected PEAD Alpha Spread:     {receipt.expected_pead_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def empire_command(args: argparse.Namespace) -> None:
    """Evaluate Cooper et al. (2008) & Titman et al. (2004) Asset Growth & Empire-Building."""
    import json
    from src.analytics.asset_growth_empire import evaluate_asset_growth_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    cur_assets = getattr(args, "current_assets", None)
    if cur_assets is not None:
        cur_assets = float(cur_assets)
    prior_assets = getattr(args, "prior_assets", None)
    if prior_assets is not None:
        prior_assets = float(prior_assets)
    cur_capex = getattr(args, "current_capex", None)
    if cur_capex is not None:
        cur_capex = float(cur_capex)
    hist_capex = getattr(args, "historical_capex", None)
    if hist_capex is not None:
        hist_capex = float(hist_capex)
    fcf_pct = getattr(args, "fcf_to_assets", None)
    if fcf_pct is not None:
        fcf_pct = float(fcf_pct)
    debt_pct = getattr(args, "debt_to_assets", None)
    if debt_pct is not None:
        debt_pct = float(debt_pct)

    try:
        receipt = evaluate_asset_growth_profile(
            ticker=ticker,
            current_total_assets=cur_assets,
            prior_total_assets=prior_assets,
            current_capex_to_sales_pct=cur_capex,
            historical_3yr_capex_to_sales_pct=hist_capex,
            fcf_to_assets_pct=fcf_pct,
            debt_to_assets_pct=debt_pct,
        )
    except Exception as ex:
        print(f"\nError: Asset Growth & Empire-Building evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    disc_str = "YES (DISCIPLINED CAPITAL RESTRAINT / RETURN)" if receipt.is_disciplined_allocator else "NO"
    trap_str = "YES (EMPIRE-BUILDING OVERINVESTMENT TRAP)" if receipt.is_empire_builder_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Cooper et al. (2008) & Titman et al. (2004) Asset Growth Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Balance Sheet Asset Growth & CapEx Intensity:")
    print(f"    Current Total Assets (t):       ${receipt.current_total_assets:>10,.2f}M")
    print(f"    Prior Total Assets (t-1):       ${receipt.prior_total_assets:>10,.2f}M")
    print(f"    YoY Total Asset Growth (AG):    {receipt.asset_growth_pct:>+10.2f}% (Cooper-Gulen-Schill)")
    print(f"    Current CapEx / Sales:          {receipt.current_capex_to_sales_pct:>10.2f}%")
    print(f"    3-Yr Benchmark CapEx / Sales:   {receipt.historical_3yr_capex_to_sales_pct:>10.2f}%")
    print(f"    Abnormal Capital Invest (ACI):  {receipt.abnormal_capital_investment:>+10.4f} (Titman-Wei-Xie)")
    print("-" * 80)
    print("  Jensen (1986) Agency Discretion & Empire-Building Inferences:")
    print(f"    Jensen Agency Discretion Index: {receipt.jensen_agency_discretion_index:>10.2f} / 1.00")
    print(f"    Empire-Building Overinv Score:  {receipt.empire_building_score:>+10.2f}")
    print("-" * 80)
    print("  Capital Allocation Regime & Alpha Projections:")
    print(f"    Capital Allocation Regime:      {receipt.regime}")
    print(f"    Disciplined Capital Allocator:  {disc_str}")
    print(f"    Empire-Builder Overinv Trap:    {trap_str}")
    print(f"    Expected Allocation Alpha:      {receipt.expected_allocation_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def payout_command(args: argparse.Namespace) -> None:
    """Evaluate Boudoukh et al. (2007) & Pontiff & Woodgate (2008) Net Payout Yield & Share Issuance."""
    import json
    from src.analytics.net_payout_yield import evaluate_net_payout_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    mcap = getattr(args, "market_cap", None)
    if mcap is not None:
        mcap = float(mcap)
    div = getattr(args, "dividends", None)
    if div is not None:
        div = float(div)
    buybacks = getattr(args, "repurchases", None)
    if buybacks is not None:
        buybacks = float(buybacks)
    issuance = getattr(args, "issuance", None)
    if issuance is not None:
        issuance = float(issuance)
    cur_sh = getattr(args, "current_shares", None)
    if cur_sh is not None:
        cur_sh = float(cur_sh)
    pri_sh = getattr(args, "prior_shares", None)
    if pri_sh is not None:
        pri_sh = float(pri_sh)
    fcf = getattr(args, "free_cash_flow", None)
    if fcf is not None:
        fcf = float(fcf)

    try:
        receipt = evaluate_net_payout_profile(
            ticker=ticker,
            market_cap=mcap,
            dividends=div,
            share_repurchases=buybacks,
            equity_issuance=issuance,
            current_shares=cur_sh,
            prior_shares=pri_sh,
            free_cash_flow=fcf,
        )
    except Exception as ex:
        print(f"\nError: Net Payout Yield & Share Issuance evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    can_str = "YES (SHARE-CANNIBAL COMPOUNDER)" if receipt.is_share_cannibal else "NO"
    uns_str = "YES (UNCOVERED DEBT-FUNDED PAYOUT TRAP)" if receipt.is_unsustainable_debt_payout else "NO"
    dil_str = "YES (NET EQUITY ISSUANCE / DILUTION TRAP)" if receipt.is_dilution_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Boudoukh et al. (2007) & Pontiff-Woodgate (2008) Payout Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_cap:,.2f}M")
    print("-" * 80)
    print("  Corporate Distribution & Net Payout Yield Components:")
    print(f"    Cash Dividend Yield (D/P):      {receipt.dividend_yield_pct:>10.2f}%")
    print(f"    Gross Buyback Yield (B/P):      {receipt.gross_buyback_yield_pct:>10.2f}%")
    print(f"    Gross Issuance Dilution (I/P):  {receipt.gross_issuance_yield_pct:>10.2f}%")
    print(f"    Total Net Payout Yield (NPY):   {receipt.net_payout_yield_pct:>+10.2f}% (Boudoukh et al.)")
    print("-" * 80)
    print("  Share Count Dynamics & Free Cash Flow Coverage:")
    print(f"    Current Diluted Shares (t):     {receipt.current_shares:>10.2f}M")
    print(f"    Prior Diluted Shares (t-1):     {receipt.prior_shares:>10.2f}M")
    print(f"    Composite Share Issuance (CSI): {receipt.composite_share_issuance_pct:>+10.2f}% (Pontiff-Woodgate)")
    print(f"    FCF Payout Coverage Ratio:      {receipt.fcf_payout_coverage_ratio:>10.2f}x (Safe >= 1.00x)")
    print("-" * 80)
    print("  Payout Regime & Shareholder-Yield Alpha Dynamics:")
    print(f"    Capital Distribution Regime:    {receipt.regime}")
    print(f"    Share-Cannibal Compounder:      {can_str}")
    print(f"    Unsustainable Debt Payout:      {uns_str}")
    print(f"    Shareholder Dilution Trap:      {dil_str}")
    print(f"    Expected Shareholder Alpha:     {receipt.expected_payout_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def noa_command(args: argparse.Namespace) -> None:
    """Evaluate Hirshleifer, Hou, Teoh & Zhang (2004) Net Operating Assets (NOA) & Balance Sheet Bloat."""
    import json
    from src.analytics.noa_bloat import evaluate_noa_bloat_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    ta = getattr(args, "total_assets", None)
    if ta is not None:
        ta = float(ta)
    prior_ta = getattr(args, "prior_assets", None)
    if prior_ta is not None:
        prior_ta = float(prior_ta)
    cash = getattr(args, "cash", None)
    if cash is not None:
        cash = float(cash)
    debt = getattr(args, "debt", None)
    if debt is not None:
        debt = float(debt)
    equity = getattr(args, "equity", None)
    if equity is not None:
        equity = float(equity)
    prev_snoa = getattr(args, "prior_snoa", None)
    if prev_snoa is not None:
        prev_snoa = float(prev_snoa)

    try:
        receipt = evaluate_noa_bloat_profile(
            ticker=ticker,
            total_assets=ta,
            prior_total_assets=prior_ta,
            cash_and_equivalents=cash,
            total_debt=debt,
            book_equity=equity,
            prior_snoa=prev_snoa,
        )
    except Exception as ex:
        print(f"\nError: NOA & Balance Sheet Bloat evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lean_str = "YES (LEAN CASH-GENERATIVE FORTRESS)" if receipt.is_lean_cash_fortress else "NO"
    bloat_str = "YES (ACUTE BALANCE SHEET BLOAT TRAP)" if receipt.is_bloated_balance_sheet_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hirshleifer, Hou, Teoh & Zhang (2004) NOA Bloat Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Balance Sheet Operating Decomposition ($M):")
    print(f"    Current Total Assets (t):       ${receipt.total_assets:>10,.2f}M")
    print(f"    Prior Total Assets (t-1):       ${receipt.prior_total_assets:>10,.2f}M")
    print(f"    Cash & Short-Term Investments:  ${receipt.cash_and_equivalents:>10,.2f}M")
    print(f"    Total Short & Long-Term Debt:   ${receipt.total_debt:>10,.2f}M")
    print(f"    Shareholders' Book Equity:      ${receipt.book_equity:>10,.2f}M")
    print(f"    Operating Assets (OA):          ${receipt.operating_assets:>10,.2f}M")
    print(f"    Operating Liabilities (OL):     ${receipt.operating_liabilities:>10,.2f}M")
    print(f"    Net Operating Assets (NOA):     ${receipt.net_operating_assets:>10,.2f}M (OA - OL)")
    print("-" * 80)
    print("  Scaled NOA Ratios & Cash Conversion Efficiency:")
    print(f"    Scaled NOA Ratio (SNOA):        {receipt.scaled_noa_ratio:>+10.4f} (NOA / Prior TA)")
    print(f"    YoY Change in SNOA (dSNOA):     {receipt.delta_snoa:>+10.4f}")
    print(f"    Cash Conversion Efficiency:     {receipt.cash_conversion_efficiency:>10.2f} / 1.00")
    print("-" * 80)
    print("  Balance Sheet Bloat Regime & Alpha Projections:")
    print(f"    NOA Accounting Regime:          {receipt.regime}")
    print(f"    Lean Cash-Generative Fortress:  {lean_str}")
    print(f"    Acute Balance Sheet Bloat Trap: {bloat_str}")
    print(f"    Expected NOA Alpha Spread:      {receipt.expected_noa_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def dispersion_command(args: argparse.Namespace) -> None:
    """Evaluate Diether, Malloy & Scherbina (2002) & Miller (1977) Analyst Forecast Dispersion."""
    import json
    from src.analytics.belief_dispersion import evaluate_belief_dispersion_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    mean_eps = getattr(args, "mean_eps", None)
    if mean_eps is not None:
        mean_eps = float(mean_eps)
    std_eps = getattr(args, "std_eps", None)
    if std_eps is not None:
        std_eps = float(std_eps)
    analysts = getattr(args, "analysts", None)
    if analysts is not None:
        analysts = int(analysts)
    fee = getattr(args, "borrow_fee", None)
    if fee is not None:
        fee = float(fee)
    inst_own = getattr(args, "inst_ownership", None)
    if inst_own is not None:
        inst_own = float(inst_own)

    try:
        receipt = evaluate_belief_dispersion_profile(
            ticker=ticker,
            consensus_mean_eps=mean_eps,
            forecast_std_eps=std_eps,
            analyst_count=analysts,
            short_borrow_fee_pct=fee,
            institutional_ownership_pct=inst_own,
        )
    except Exception as ex:
        print(f"\nError: Analyst Forecast Dispersion evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    cons_str = "YES (HIGH-CONSENSUS COMPOUNDER)" if receipt.is_high_consensus_compounder else "NO"
    trap_str = "YES (MILLER OPTIMISM OVERPRICING TRAP)" if receipt.is_miller_overpricing_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Diether et al. (2002) & Miller (1977) Belief Dispersion Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Analyst Consensus & Short-Sale Friction Inputs:")
    print(f"    Consensus Mean EPS Forecast:    ${receipt.consensus_mean_eps:>10.4f}")
    print(f"    Forecast Std Deviation (sigma): ${receipt.forecast_std_eps:>10.4f}")
    print(f"    Covering Analyst Count (N):     {receipt.analyst_count:>10d} analysts")
    print(f"    Annual Short Borrow Fee:        {receipt.short_borrow_fee_pct:>10.2f}%")
    print(f"    Institutional Ownership:        {receipt.institutional_ownership_pct:>10.2f}%")
    print("-" * 80)
    print("  Belief Dispersion & Miller (1977) Overpricing Inferences:")
    print(f"    Diether-Malloy Dispersion (Dt): {receipt.dispersion_ratio:>10.4f} (sigma / |Mean EPS|)")
    print(f"    Short-Sale Friction Index:      {receipt.short_sale_friction_index:>10.2f} / 1.00")
    print(f"    Miller Overpricing Wedge:       {receipt.miller_overpricing_wedge:>10.2f} / 3.50")
    print("-" * 80)
    print("  Dispersion Regime & Alpha Projections:")
    print(f"    Belief Dispersion Regime:       {receipt.regime}")
    print(f"    High-Consensus Compounder:      {cons_str}")
    print(f"    Miller Overpricing Trap:        {trap_str}")
    print(f"    Expected Dispersion Alpha:      {receipt.expected_dispersion_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def catering_command(args: argparse.Namespace) -> None:
    """Evaluate Polk & Sapienza (2009) Catering Theory of Investment & Valuation Mispricing."""
    import json
    from src.analytics.catering_investment import evaluate_catering_investment_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    capex = getattr(args, "capex", None)
    if capex is not None:
        capex = float(capex)
    ppent_lag = getattr(args, "ppent_lag", None)
    if ppent_lag is not None:
        ppent_lag = float(ppent_lag)
    tobins_q = getattr(args, "tobins_q", None)
    if tobins_q is not None:
        tobins_q = float(tobins_q)
    cf_ratio = getattr(args, "cash_flow_ratio", None)
    if cf_ratio is not None:
        cf_ratio = float(cf_ratio)
    mispricing = getattr(args, "mispricing_score", None)
    if mispricing is not None:
        mispricing = float(mispricing)
    turnover = getattr(args, "turnover_pct", None)
    if turnover is not None:
        turnover = float(turnover)

    try:
        receipt = evaluate_catering_investment_profile(
            ticker=ticker,
            capex_amount=capex,
            lagged_net_ppe=ppent_lag,
            tobins_q=tobins_q,
            cash_flow_to_capital=cf_ratio,
            discretionary_mispricing_score=mispricing,
            annual_turnover_pct=turnover,
        )
    except Exception as ex:
        print(f"\nError: Catering Investment evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    disc_str = "YES (DISCIPLINED FUNDAMENTAL ALLOCATOR)" if receipt.is_disciplined_allocator else "NO"
    trap_str = "YES (OVERVALUED CATERING CAPEX TRAP)" if receipt.is_catering_capex_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Polk & Sapienza (2009) Catering Theory of Investment Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Corporate Investment & Valuation Mispricing Inputs:")
    print(f"    Annual Capital Expenditure:     ${receipt.capex_amount:>10,.2f}M")
    print(f"    Lagged Net PPE (K_t-1):         ${receipt.lagged_net_ppe:>10,.2f}M")
    print(f"    Tobin's Q Valuation Ratio:      {receipt.tobins_q:>10.2f}x")
    print(f"    Cash Flow / Lagged PPE Ratio:   {receipt.cash_flow_to_capital:>10.2f}")
    print(f"    Discretionary Mispricing (DMP): {receipt.discretionary_mispricing_score:>+10.2f}")
    print(f"    Annual Share Turnover:          {receipt.annual_turnover_pct:>10.1f}%")
    print("-" * 80)
    print("  Polk-Sapienza (2009) Catering Decomposition:")
    print(f"    Investment-to-Capital (IK_t):   {receipt.investment_to_capital_ratio:>10.4f}")
    print(f"    Fundamental Q Benchmark Rate:   {receipt.fundamental_q_investment_rate:>10.4f}")
    print(f"    Residual Abnormal Investment:   {receipt.residual_abnormal_investment:>+10.4f}")
    print(f"    Short-Horizon Turnover Mult.:   {receipt.short_horizon_turnover_multiplier:>10.2f}x")
    print(f"    Catering Distortion Index:      {receipt.catering_distortion_index:>+10.4f}")
    print("-" * 80)
    print("  Catering Regime & Alpha Projections:")
    print(f"    Catering Investment Regime:     {receipt.regime}")
    print(f"    Disciplined Allocator:          {disc_str}")
    print(f"    Overvalued Catering CapEx Trap: {trap_str}")
    print(f"    Expected Catering Alpha:        {receipt.expected_catering_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def commonality_command(args: argparse.Namespace) -> None:
    """Evaluate Chordia, Roll & Subrahmanyam (2000, 2001, 2002) Commonality in Liquidity & Order Imbalance."""
    import json
    from src.analytics.liquidity_commonality import evaluate_liquidity_commonality_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    spread_beta = getattr(args, "spread_beta", None)
    if spread_beta is not None:
        spread_beta = float(spread_beta)
    depth_beta = getattr(args, "depth_beta", None)
    if depth_beta is not None:
        depth_beta = float(depth_beta)
    liq_r2 = getattr(args, "liquidity_r2", None)
    if liq_r2 is not None:
        liq_r2 = float(liq_r2)
    oib = getattr(args, "order_imbalance", None)
    if oib is not None:
        oib = float(oib)
    oib_ac = getattr(args, "oib_autocorr", None)
    if oib_ac is not None:
        oib_ac = float(oib_ac)
    down_surge = getattr(args, "down_market_surge", None)
    if down_surge is not None:
        down_surge = float(down_surge)

    try:
        receipt = evaluate_liquidity_commonality_profile(
            ticker=ticker,
            spread_commonality_beta=spread_beta,
            depth_commonality_beta=depth_beta,
            liquidity_market_r2=liq_r2,
            signed_order_imbalance=oib,
            oib_autocorrelation=oib_ac,
            down_market_illiquidity_surge=down_surge,
        )
    except Exception as ex:
        print(f"\nError: Liquidity Commonality evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    haven_str = "YES (IDIOSYNCRATIC LIQUIDITY HAVEN)" if receipt.is_idiosyncratic_liquidity_haven else "NO"
    trap_str = "YES (SYSTEMIC LIQUIDITY CONTAGION TRAP)" if receipt.is_systemic_contagion_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Chordia et al. (2000, 2001) Liquidity Commonality Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Microstructure Co-Movement & Order Imbalance Inputs:")
    print(f"    Spread Commonality Beta:        {receipt.spread_commonality_beta:>+10.4f}")
    print(f"    Depth Commonality Beta:         {receipt.depth_commonality_beta:>+10.4f}")
    print(f"    Market Liquidity Model R^2:     {receipt.liquidity_market_r2:>10.4f}")
    print(f"    Signed Order Imbalance (OIB):   {receipt.signed_order_imbalance:>+10.4f}")
    print(f"    OIB First-Order Autocorrelation:{receipt.oib_autocorrelation:>+10.4f}")
    print(f"    Down-Market Illiquidity Surge:  {receipt.down_market_illiquidity_surge:>10.2f}x")
    print("-" * 80)
    print("  Chordia-Roll-Subrahmanyam Microstructure Inferences:")
    print(f"    Effective Commonality Beta:     {receipt.effective_commonality_beta:>+10.4f}")
    print(f"    Order-Splitting Pressure Score: {receipt.order_splitting_pressure_score:>10.4f} / 2.00")
    print(f"    Systemic Inventory Contagion:   {receipt.systemic_inventory_contagion_index:>10.4f} / 3.50")
    print("-" * 80)
    print("  Commonality Regime & Execution Alpha Projections:")
    print(f"    Liquidity Commonality Regime:   {receipt.regime}")
    print(f"    Idiosyncratic Liquidity Haven:  {haven_str}")
    print(f"    Systemic Contagion Trap:        {trap_str}")
    print(f"    Expected Commonality Alpha:     {receipt.expected_commonality_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def supply_chain_command(args: argparse.Namespace) -> None:
    """Evaluate Cohen & Frazzini (2008) & Ahern (2013) Economic Links & Supply-Chain Customer Momentum."""
    import json
    from src.analytics.supply_chain_momentum import evaluate_supply_chain_momentum_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    cust_ret = getattr(args, "customer_return", None)
    if cust_ret is not None:
        cust_ret = float(cust_ret)
    supp_ret = getattr(args, "supplier_return", None)
    if supp_ret is not None:
        supp_ret = float(supp_ret)
    rev_share = getattr(args, "revenue_share", None)
    if rev_share is not None:
        rev_share = float(rev_share)
    shared_cov = getattr(args, "shared_coverage", None)
    if shared_cov is not None:
        shared_cov = float(shared_cov)
    centrality = getattr(args, "network_centrality", None)
    if centrality is not None:
        centrality = float(centrality)

    try:
        receipt = evaluate_supply_chain_momentum_profile(
            ticker=ticker,
            customer_portfolio_return=cust_ret,
            supplier_own_return=supp_ret,
            customer_revenue_share=rev_share,
            shared_coverage_ratio=shared_cov,
            network_centrality_score=centrality,
        )
    except Exception as ex:
        print(f"\nError: Supply-Chain Momentum evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    lead_str = "YES (POSITIVE CUSTOMER SPILLOVER LEADER)" if receipt.is_positive_spillover_leader else "NO"
    trap_str = "YES (UPSTREAM DEMAND COLLAPSE TRAP)" if receipt.is_upstream_demand_collapse_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Cohen & Frazzini (2008) & Ahern (2013) Supply-Chain Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Economic Links & Production Network Inputs:")
    print(f"    Principal Customer Return:      {receipt.customer_portfolio_return:>+10.2%}")
    print(f"    Supplier Own Return:            {receipt.supplier_own_return:>+10.2%}")
    print(f"    Customer Revenue Share (w_C):   {receipt.customer_revenue_share:>10.1%}")
    print(f"    Shared Analyst Coverage Ratio:  {receipt.shared_coverage_ratio:>10.1%}")
    print(f"    Ahern Network Centrality Score: {receipt.network_centrality_score:>10.2f} / 1.00")
    print("-" * 80)
    print("  Cohen-Frazzini Limited-Attention Spillover Inferences:")
    print(f"    Economic Link Passthrough Beta: {receipt.economic_link_beta:>10.4f}")
    print(f"    Unpriced Return Wedge (CSRW):   {receipt.customer_supplier_return_wedge:>+10.4f}")
    print(f"    Inattention Diffusion Mult.:    {receipt.inattention_diffusion_multiplier:>10.2f}x")
    print(f"    Limited-Attention Impulse (LASI):{receipt.limited_attention_spillover_impulse:>+9.4f}")
    print("-" * 80)
    print("  Supply-Chain Regime & Alpha Projections:")
    print(f"    Supply-Chain Momentum Regime:   {receipt.regime}")
    print(f"    Positive Spillover Leader:      {lead_str}")
    print(f"    Upstream Demand Collapse Trap:  {trap_str}")
    print(f"    Expected Supply-Chain Alpha:    {receipt.expected_supply_chain_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def governance_command(args: argparse.Namespace) -> None:
    """Evaluate Gompers, Ishii & Metrick (2003) & Bebchuk et al. (2009) Corporate Governance & Entrenchment."""
    import json
    from src.analytics.governance_entrenchment import evaluate_governance_entrenchment_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    e_idx = getattr(args, "e_index", None)
    if e_idx is not None:
        e_idx = int(e_idx)
    g_idx = getattr(args, "g_index", None)
    if g_idx is not None:
        g_idx = int(g_idx)
    wedge = getattr(args, "dual_class_wedge", None)
    if wedge is not None:
        wedge = float(wedge)
    indep = getattr(args, "board_independence", None)
    if indep is not None:
        indep = float(indep)
    fcf_ret = getattr(args, "fcf_retention", None)
    if fcf_ret is not None:
        fcf_ret = float(fcf_ret)

    try:
        receipt = evaluate_governance_entrenchment_profile(
            ticker=ticker,
            bebchuk_e_index=e_idx,
            gompers_g_index=g_idx,
            dual_class_voting_wedge=wedge,
            board_independence_ratio=indep,
            unreturned_fcf_ratio=fcf_ret,
        )
    except Exception as ex:
        print(f"\nError: Corporate Governance evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    dem_str = "YES (SHAREHOLDER DEMOCRACY COMPOUNDER)" if receipt.is_shareholder_democracy else "NO"
    dict_str = "YES (MANAGERIAL DICTATORSHIP TRAP)" if receipt.is_managerial_dictatorship_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Gompers et al. (2003) & Bebchuk et al. (2009) Governance Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Constitutional Charter & Managerial Agency Inputs:")
    print(f"    Bebchuk Entrenchment (E-Index): {receipt.bebchuk_e_index:>10d} / 6")
    print(f"    Gompers Governance (G-Index):   {receipt.gompers_g_index:>10d} / 24")
    print(f"    Other IRRC Provisions (G - E):  {receipt.other_irrc_provisions:>10d} / 18")
    print(f"    Dual-Class Voting Wedge:        {receipt.dual_class_voting_wedge:>10.1%}")
    print(f"    Board Independence Ratio:       {receipt.board_independence_ratio:>10.1%}")
    print(f"    Unreturned Free Cash Flow:      {receipt.unreturned_fcf_ratio:>10.1%}")
    print("-" * 80)
    print("  Entrenchment & Jensen (1986) Agency Cost Inferences:")
    print(f"    Composite Entrenchment (CMES):  {receipt.composite_entrenchment_score:>10.4f} / 1.00")
    print(f"    Agency Cost Wedge Index (ACWI): {receipt.agency_cost_wedge_index:>10.4f} / 2.50")
    print("-" * 80)
    print("  Governance Regime & Alpha Projections:")
    print(f"    Corporate Governance Regime:    {receipt.regime}")
    print(f"    Shareholder Democracy:          {dem_str}")
    print(f"    Managerial Dictatorship Trap:   {dict_str}")
    print(f"    Expected Governance Alpha:      {receipt.expected_governance_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def fip_command(args: argparse.Namespace) -> None:
    """Evaluate Da, Gurun & Warachka (2014) 'Frog in the Pan' Information Discreteness & Momentum Quality."""
    import json
    from src.analytics.frog_in_the_pan import evaluate_frog_in_the_pan_profile
    from src.security.validators import validate_ticker

    ticker = validate_ticker(args.ticker)
    pret = getattr(args, "pret", None)
    if pret is not None:
        pret = float(pret)
    pct_pos = getattr(args, "pct_positive", None)
    if pct_pos is not None:
        pct_pos = float(pct_pos)
    pct_neg = getattr(args, "pct_negative", None)
    if pct_neg is not None:
        pct_neg = float(pct_neg)
    jump_share = getattr(args, "max_jump_share", None)
    if jump_share is not None:
        jump_share = float(jump_share)

    try:
        receipt = evaluate_frog_in_the_pan_profile(
            ticker=ticker,
            past_cumulative_return=pret,
            pct_positive_days=pct_pos,
            pct_negative_days=pct_neg,
            max_three_day_jump_share=jump_share,
        )
    except Exception as ex:
        print(f"\nError: Frog in the Pan evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    win_str = "YES (CONTINUOUS BOILING FROG WINNER)" if receipt.is_continuous_frog_winner else "NO"
    trap_str = "YES (CONTINUOUS BOILING FROG LOSER TRAP)" if receipt.is_continuous_frog_loser_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Da, Gurun & Warachka (2014) 'Frog in the Pan' (FIP) Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Formation Return & Daily Sign Frequency Inputs:")
    print(f"    Past Cumulative Return (PRET):  {receipt.past_cumulative_return:>+10.2%}")
    print(f"    Positive Sessions (%Pos):       {receipt.pct_positive_days:>10.1%}")
    print(f"    Negative Sessions (%Neg):       {receipt.pct_negative_days:>10.1%}")
    print(f"    Flat/Zero Sessions (%Zero):     {receipt.pct_zero_days:>10.1%}")
    print(f"    Top 3-Day Jump Concentration:   {receipt.max_three_day_jump_share:>10.1%}")
    print("-" * 80)
    print("  Da-Gurun-Warachka (2014) Information Discreteness Inferences:")
    print(f"    Information Discreteness (ID):  {receipt.information_discreteness_id:>+10.4f} [-1=Cont, +1=Disc]")
    print(f"    FIP Momentum Quality (FMQS):    {receipt.fip_momentum_quality_score:>10.4f} / 1.00")
    print("-" * 80)
    print("  FIP Regime & Momentum Continuation Projections:")
    print(f"    Frog in the Pan Regime:         {receipt.regime}")
    print(f"    Continuous Frog Winner:         {win_str}")
    print(f"    Continuous Frog Loser Trap:     {trap_str}")
    print(f"    Expected FIP Continuation Alpha:{receipt.expected_fip_alpha_pct:>+10.2f}% / year")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
