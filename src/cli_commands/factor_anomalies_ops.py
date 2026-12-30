"""Factor anomalies, behavioral finance, and earnings quality CLI commands for NextOmni Stock."""

import argparse
import json

from src.security.validators import validate_ticker


def max_lottery_command(args: argparse.Namespace) -> None:
    """Evaluate Bali, Cakici & Whitelaw (2011) Extreme Daily Return MAX Effect & Lottery Demand."""
    from src.analytics.max_lottery import evaluate_max_lottery_profile

    ticker = validate_ticker(args.ticker)
    top_n = int(getattr(args, "top_n", 5))
    lookback = int(getattr(args, "lookback", 60))

    try:
        receipt = evaluate_max_lottery_profile(
            ticker=ticker,
            top_n_days=top_n,
            lookback_window=lookback,
        )
    except Exception as ex:
        print(f"\nError: MAX lottery evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Bali et al. (2011) MAX Effect & Lottery Demand Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Sample Window:                {receipt.lookback_window} sessions (Top N Days = {receipt.top_n_days})")
    print(f"  Daily Volatility:             {receipt.daily_volatility_pct:>8.1f}% Ann (Skewness: {receipt.return_skewness:>+6.2f})")
    print("-" * 80)
    print("  Extreme Daily Return Tail Order Statistics:")
    print(f"    Single Highest Return (MAX_1):{receipt.max_1_pct:>+8.2f}%")
    print(f"    Average Top {receipt.top_n_days} Return (MAX_{receipt.top_n_days}):{receipt.max_n_pct:>+8.2f}%")
    print(f"    Average Bottom {receipt.top_n_days} Return (MIN_{receipt.top_n_days}):{receipt.min_n_pct:>+8.2f}%")
    print(f"    Max-to-Min Asymmetry Ratio:   {receipt.max_to_min_ratio:>8.2f}x")
    print("-" * 80)
    print("  Behavioral Lottery Attraction & Expected Performance Penalty:")
    print(f"    Lottery Demand Score (Λ):     {receipt.lottery_demand_score:>8.1f} / 100")
    print(f"    Expected Annualized Alpha Drag:{receipt.expected_alpha_drag_ann_pct:>+8.2f}% / year")
    print(f"    Lottery Demand Regime:        {receipt.lottery_regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def profitability_command(args: argparse.Namespace) -> None:
    """Evaluate Robert Novy-Marx (2013) Gross Profitability Premium & Asness et al. (2019) QMJ."""
    from src.analytics.gross_profitability import evaluate_gross_profitability_profile

    ticker = validate_ticker(args.ticker)
    rev = getattr(args, "revenue", None)
    if rev is not None:
        rev = float(rev)
    cost = getattr(args, "cogs", None)
    if cost is not None:
        cost = float(cost)
    assets = getattr(args, "assets", None)
    if assets is not None:
        assets = float(assets)
    debt = getattr(args, "debt", None)
    if debt is not None:
        debt = float(debt)

    try:
        receipt = evaluate_gross_profitability_profile(
            ticker=ticker,
            revenue=rev,
            cogs=cost,
            total_assets=assets,
            total_debt=debt,
        )
    except Exception as ex:
        print(f"\nError: Gross profitability evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    trap_str = "YES (Unprofitable/High Leverage)" if receipt.is_value_trap else "NO (Quality Compounder)"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Novy-Marx (2013) Gross Profitability & QMJ Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Total Revenue:                ${receipt.revenue:,.0f} (COGS: ${receipt.cogs:,.0f})")
    print(f"  Gross Profit:                 ${receipt.gross_profit:,.0f} (Margin: {receipt.gross_margin_pct:>5.1f}%)")
    print(f"  Total Book Assets:            ${receipt.total_assets:,.0f} (Debt: ${receipt.total_debt:,.0f})")
    print("-" * 80)
    print("  Novy-Marx Profitability to Capital & Turnover:")
    print(f"    Gross Profitability (GP/A): {receipt.gross_profitability_pct:>8.2f}% (Gross Profit / Assets)")
    print(f"    Asset Turnover (ATO):       {receipt.asset_turnover:>8.2f}x (Revenue / Assets)")
    print(f"    Debt-to-Assets Leverage:    {receipt.debt_to_assets_pct:>8.2f}%")
    print("-" * 80)
    print("  Asness et al. (2019) QMJ Composite Quality & Value-Trap Screening:")
    print(f"    Quality Score (Q):          {receipt.quality_score:>8.1f} / 100")
    print(f"    Value-Trap Risk Hazard:     {trap_str}")
    print(f"    Expected Annualized Alpha:  {receipt.expected_quality_alpha_ann_pct:>+8.2f}% / year")
    print(f"    Quality Factor Regime:      {receipt.quality_regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def dual_momentum_command(args: argparse.Namespace) -> None:
    """Evaluate Jegadeesh & Titman (1993, 2001) / Antonacci (2014) Dual Momentum Profile."""
    from src.analytics.dual_momentum import evaluate_dual_momentum_profile

    ticker = validate_ticker(args.ticker)
    bench = validate_ticker(getattr(args, "benchmark", "SPY") or "SPY")
    rf_rate = float(getattr(args, "rf_rate", 4.0) or 4.0)

    try:
        receipt = evaluate_dual_momentum_profile(
            ticker=ticker,
            benchmark_ticker=bench,
            rf_rate_pct=rf_rate,
        )
    except Exception as ex:
        print(f"\nError: Dual momentum evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    crash_str = (
        "YES (High Past Winner + Severe 1M Drop)"
        if receipt.has_momentum_crash_risk
        else "NO (Stable Drift)"
    )
    abs_str = (
        "BULLISH (Positive Trend > Rf, >= SMA200)"
        if receipt.is_absolute_trend_positive
        else "BEARISH (Defensive / Cash Hedge)"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Jegadeesh & Titman (1993) / Antonacci Dual Momentum Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sessions Evaluated:           {receipt.sessions_evaluated} trading days")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f} (SMA 200: ${receipt.sma_200:.2f})")
    print("-" * 80)
    print("  Jegadeesh & Titman (1993, 2001) Intermediate Momentum & Microstructure Reversal:")
    print(f"    12-2 Intermediate Momentum: {receipt.momentum_12_2_pct:>+8.2f}% (t-252 to t-21, skipping 1M)")
    print(f"    6-1 Intermediate Momentum:  {receipt.momentum_6_1_pct:>+8.2f}% (t-126 to t-21, skipping 1M)")
    print(f"    1-Month Reversal (R_1,0):   {receipt.reversal_1_0_pct:>+8.2f}% (Microstructure bounce check)")
    print(f"    Unlagged 12M Total Return:  {receipt.total_return_12m_pct:>+8.2f}%")
    print("-" * 80)
    print("  Cross-Sectional Relative Strength & Moskowitz-Grinblatt Decomposition:")
    print(f"    Benchmark 12-2 Momentum:    {receipt.benchmark_12_2_pct:>+8.2f}%")
    print(f"    Relative Momentum Spread:   {receipt.relative_momentum_spread_pct:>+8.2f}% vs {receipt.benchmark_ticker}")
    print(f"    Idiosyncratic Alpha Mom:    {receipt.idiosyncratic_momentum_pct:>+8.2f}% (Market-beta adjusted)")
    print(f"    Realized Market Beta:       {receipt.beta_to_benchmark:>8.2f}")
    print(f"    Volatility-Adjusted Sharpe: {receipt.sharpe_momentum:>8.2f} (Ann Vol: {receipt.annualized_volatility_pct:.1f}%)")
    print("-" * 80)
    print("  Gary Antonacci Dual Momentum & Crash Risk Overlay:")
    print(f"    Absolute Trend Filter:      {abs_str}")
    print(f"    Momentum Crash Risk:        {crash_str}")
    print(f"    Expected Annualized Alpha:  {receipt.expected_momentum_alpha_pct:>+8.2f}% / year")
    print(f"    Momentum Regime:            {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def bab_command(args: argparse.Namespace) -> None:
    """Evaluate Andrea Frazzini & Lasse Heje Pedersen (2014) Betting Against Beta (BAB) Profile."""
    from src.analytics.betting_against_beta import evaluate_bab_profile

    ticker = validate_ticker(args.ticker)
    bench = validate_ticker(getattr(args, "benchmark", "SPY") or "SPY")
    rf_rate = float(getattr(args, "rf_rate", 4.0) or 4.0)
    erp = float(getattr(args, "market_premium", 6.0) or 6.0)

    try:
        receipt = evaluate_bab_profile(
            ticker=ticker,
            benchmark_ticker=bench,
            rf_rate_pct=rf_rate,
            equity_risk_premium_pct=erp,
        )
    except Exception as ex:
        print(f"\nError: Betting Against Beta evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Frazzini & Pedersen (2014) Betting Against Beta (BAB) Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sessions Evaluated:           {receipt.sessions_evaluated} trading days")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Systematic Market Risk & Vasicek (1973) Bayesian Shrinkage:")
    print(f"    Raw Sample Beta (β_raw):    {receipt.raw_beta:>8.2f} (ρ = {receipt.correlation_to_benchmark:.2f})")
    print(f"    Vasicek Shrunk Beta (β*):   {receipt.shrunk_beta:>8.2f} (0.60·β_raw + 0.40·1.0)")
    print(f"    Asset Realized Volatility:  {receipt.asset_annualized_volatility_pct:>8.1f}% Ann (Bench Vol: {receipt.benchmark_annualized_volatility_pct:.1f}%)")
    print("-" * 80)
    print("  Security Market Line (SML) & Jensen's Alpha:")
    print(f"    Realized Annual Return:     {receipt.realized_annualized_return_pct:>+8.2f}% / year")
    print(f"    CAPM Expected Return:       {receipt.capm_expected_return_pct:>+8.2f}% / year (Rf={rf_rate:.1f}%, ERP={erp:.1f}%)")
    print(f"    Jensen's Alpha (α_i):       {receipt.jensen_alpha_pct:>+8.2f}% / year")
    print("-" * 80)
    print("  Frazzini-Pedersen Leverage Multiplier & BAB Spread:")
    print(f"    Optimal BAB Multiplier:     {receipt.bab_leverage_multiplier:>8.2f}x (1.0 / β*)")
    print(f"    Expected BAB Factor Alpha:  {receipt.expected_bab_spread_pct:>+8.2f}% / year")
    print(f"    Low-Beta Compounder:        {'YES' if receipt.is_low_beta_compounder else 'NO'}")
    print(f"    High-Beta Overpriced Drag:  {'YES (Overpriced)' if receipt.is_high_beta_overpriced else 'NO'}")
    print(f"    BAB Factor Regime:          {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def reversal_command(args: argparse.Namespace) -> None:
    """Evaluate Narasimhan Jegadeesh (1990) & Bruce Lehmann (1990) Short-Term Reversal Profile."""
    from src.analytics.short_term_reversal import evaluate_short_term_reversal_profile

    ticker = validate_ticker(args.ticker)
    bench = validate_ticker(getattr(args, "benchmark", "SPY") or "SPY")

    try:
        receipt = evaluate_short_term_reversal_profile(
            ticker=ticker,
            benchmark_ticker=bench,
        )
    except Exception as ex:
        print(f"\nError: Short-term reversal evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    dip_str = (
        "YES (High-Conviction Pullback in Bull Trend)"
        if receipt.is_liquidity_dip_buy
        else "NO"
    )
    knife_str = (
        "YES (Avoid - Falling Knife in Bear Trend)"
        if receipt.is_falling_knife
        else "NO"
    )
    trend_str = (
        "BULLISH (12-2 Mom > 0, Price >= SMA200)"
        if receipt.is_bullish_intermediate_trend
        else "BEARISH (Downtrend)"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Jegadeesh & Lehmann (1990) Short-Term Reversal Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker} (Benchmark: {receipt.benchmark_ticker})")
    print(f"  Sessions Evaluated:           {receipt.sessions_evaluated} trading days")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print("-" * 80)
    print("  Short-Term Weekly Returns & Microstructure Serial Correlation:")
    print(f"    1-Week Return (R_1w):       {receipt.return_1w_pct:>+8.2f}% (t-5 to t)")
    print(f"    2-Week Return (R_2w):       {receipt.return_2w_pct:>+8.2f}% (t-10 to t)")
    print(f"    Benchmark 1-Week Return:    {receipt.benchmark_1w_pct:>+8.2f}%")
    print(f"    Excess 1-Week Return:       {receipt.excess_return_1w_pct:>+8.2f}% vs {receipt.benchmark_ticker}")
    print(f"    Serial Correlation (ρ_1):   {receipt.serial_correlation_rho1:>8.2f} (Daily first-order autocovariance)")
    print(f"    Roll (1984) Spread Proxy:   {receipt.roll_spread_proxy_pct:>8.2f}% (Bid-ask bounce cost)")
    print(f"    Volume Shock Z-Score:       {receipt.volume_shock_zscore:>8.2f}σ (Liquidity selling intensity)")
    print("-" * 80)
    print("  Trend Confluence & Liquidity Dip Filtering:")
    print(f"    12-2 Intermediate Momentum: {receipt.intermediate_momentum_12_2_pct:>+8.2f}%")
    print(f"    Macro Trend Status:         {trend_str}")
    print(f"    Liquidity Dip Buy Signal:   {dip_str}")
    print(f"    Falling Knife Warning:      {knife_str}")
    print(f"    Expected Rebound Alpha:     {receipt.expected_contrarian_alpha_pct:>+8.2f}% / year")
    print(f"    Reversal Regime:            {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def distress_command(args: argparse.Namespace) -> None:
    """Evaluate John Y. Campbell et al. (2008) Financial Distress Risk Hazard Profile."""
    from src.analytics.distress_risk import evaluate_distress_risk_profile

    ticker = validate_ticker(args.ticker)
    mcap = getattr(args, "market_cap", None)
    if mcap is not None:
        mcap = float(mcap)
    debt = getattr(args, "debt", None)
    if debt is not None:
        debt = float(debt)
    ni = getattr(args, "net_income", None)
    if ni is not None:
        ni = float(ni)
    cash = getattr(args, "cash", None)
    if cash is not None:
        cash = float(cash)

    try:
        receipt = evaluate_distress_risk_profile(
            ticker=ticker,
            market_cap=mcap,
            total_liabilities=debt,
            net_income=ni,
            cash_equivalents=cash,
        )
    except Exception as ex:
        print(f"\nError: Financial distress evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    safe_str = "YES (Impeccable Solvency)" if receipt.is_solvent_safe_haven else "NO"
    trap_str = "YES (High Failure Risk - Avoid Zombie)" if receipt.is_distress_trap else "NO"

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Campbell, Hilscher & Szilagyi (2008) Distress Risk Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_cap:,.0f}")
    print(f"  Market-Adjusted Assets (MTA): ${receipt.market_adjusted_assets:,.0f}")
    print("-" * 80)
    print("  Campbell et al. Dynamic Multi-Period Balance Sheet & Market Covariates:")
    print(f"    Total Liabilities / MTA:    {receipt.tlmta_pct:>8.2f}% (Market-implied leverage)")
    print(f"    Net Income / MTA (NIMTA):   {receipt.nimta_pct:>+8.2f}% (Operating capital efficiency)")
    print(f"    Cash Buffer / MTA (CASHMTA):{receipt.cashmta_pct:>8.2f}% (Liquidity cushion)")
    print(f"    Annualized Volatility:      {receipt.annualized_volatility_pct:>8.1f}% Ann (SIGMA)")
    print(f"    Excess Trailing Return:     {receipt.excess_trailing_return_pct:>+8.2f}% (EXRET momentum)")
    print("-" * 80)
    print("  Dynamic Failure Hazard & Financial Distress Puzzle Spread:")
    print(f"    CHS Linear Logit Score (z): {receipt.chs_linear_index:>8.2f}")
    print(f"    12-Month Failure Hazard (P):{receipt.distress_probability_12m_pct:>8.2f}% (Default/Bankruptcy probability)")
    print(f"    Solvent Safe Haven:         {safe_str}")
    print(f"    Distress Risk Trap:         {trap_str}")
    print(f"    Expected Annualized Alpha:  {receipt.expected_distress_alpha_pct:>+8.2f}% / year")
    print(f"    Solvency Factor Regime:     {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def sentiment_command(args: argparse.Namespace) -> None:
    """Evaluate Malcolm Baker & Jeffrey Wurgler (2006) Cross-Sectional Sentiment Profile."""
    from src.analytics.investor_sentiment import evaluate_investor_sentiment_profile

    ticker = validate_ticker(args.ticker)
    sent_idx = float(getattr(args, "market_sentiment", 0.0) or 0.0)
    margin = getattr(args, "net_margin", None)
    if margin is not None:
        margin = float(margin)
    mcap = getattr(args, "market_cap", None)
    if mcap is not None:
        mcap = float(mcap)

    try:
        receipt = evaluate_investor_sentiment_profile(
            ticker=ticker,
            market_sentiment_index=sent_idx,
            net_profit_margin_pct=margin,
            market_cap=mcap,
        )
    except Exception as ex:
        print(f"\nError: Investor sentiment evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    bubble_str = (
        "YES (Euphoric Sentiment + High Speculation)"
        if receipt.is_speculative_bubble
        else "NO"
    )
    bargain_str = (
        "YES (Panicked Sentiment + Oversold Speculation)"
        if receipt.is_contrarian_bargain
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Baker & Wurgler (2006) Investor Sentiment Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_cap:,.0f}")
    print("-" * 80)
    print("  Baker & Wurgler Subjectivity & Limits to Arbitrage Covariates:")
    print(f"    Annualized Volatility:      {receipt.annualized_volatility_pct:>8.1f}% Ann (Arbitrage risk)")
    print(f"    Net Profit Margin:          {receipt.net_profit_margin_pct:>+8.1f}% (Cash flow subjectivity)")
    print(f"    MAX_5 Lottery Demand:       {receipt.max_daily_return_5d_pct:>8.2f}% (Retail speculation)")
    print(f"    Firm Speculative Index (S): {receipt.speculative_index:>8.1f} / 100")
    print("-" * 80)
    print("  Cross-Sectional Sentiment Sensitivity & Reversal Dynamics:")
    print(f"    Macro Sentiment Index (I):  {receipt.market_sentiment_index:>+8.2f}σ (Standardized wave)")
    print(f"    Equity Sentiment Beta:      {receipt.sentiment_beta:>+8.2f} (Sensitivity to sentiment)")
    print(f"    Speculative Bubble Risk:    {bubble_str}")
    print(f"    Contrarian Bargain Rebound: {bargain_str}")
    print(f"    Expected Sentiment Alpha:   {receipt.expected_sentiment_alpha_pct:>+8.2f}% / year")
    print(f"    Sentiment Factor Regime:    {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def arbitrage_asymmetry_command(args: argparse.Namespace) -> None:
    """Evaluate Robert F. Stambaugh, Jianfeng Yu & Yu Yuan (2012, 2015) Short-Sale Impediments & Arbitrage Asymmetry."""
    from src.analytics.arbitrage_asymmetry import evaluate_arbitrage_asymmetry_profile

    ticker = validate_ticker(args.ticker)
    sent_idx = float(getattr(args, "market_sentiment", 0.0) or 0.0)
    borrow_fee = getattr(args, "borrow_fee", None)
    if borrow_fee is not None:
        borrow_fee = float(borrow_fee)
    short_interest = getattr(args, "short_interest", None)
    if short_interest is not None:
        short_interest = float(short_interest)
    dtc = getattr(args, "days_to_cover", None)
    if dtc is not None:
        dtc = float(dtc)

    try:
        receipt = evaluate_arbitrage_asymmetry_profile(
            ticker=ticker,
            market_sentiment_index=sent_idx,
            borrow_fee_annual_pct=borrow_fee,
            short_interest_pct_float=short_interest,
            days_to_cover=dtc,
        )
    except Exception as ex:
        print(f"\nError: Arbitrage asymmetry evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    severe_str = (
        "YES (High Overpricing Hazard)"
        if receipt.is_severe_overpriced
        else "NO"
    )
    squeeze_str = (
        "YES (Acute Short Squeeze Risk)"
        if receipt.is_squeeze_risk
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Stambaugh, Yu & Yuan (2012) Arbitrage Asymmetry Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_cap:,.0f}")
    print("-" * 80)
    print("  Short-Sale Impediment & Friction Covariates:")
    print(f"    Idiosyncratic Volatility:   {receipt.idiosyncratic_volatility_pct:>8.1f}% Ann (Arbitrage risk)")
    print(f"    Annualized Borrow Fee:      {receipt.borrow_fee_annual_pct:>8.2f}% / yr (Cost to borrow)")
    print(f"    Short Interest (% Float):   {receipt.short_interest_pct_float:>8.1f}% of float")
    print(f"    Days to Cover (DTC):        {receipt.days_to_cover:>8.1f} sessions")
    print(f"    Daily Share Turnover:       {receipt.daily_turnover_pct:>8.2f}% per session")
    print(f"    Short Impediment Index (I): {receipt.short_sale_impediment_index:>8.1f} / 100")
    print("-" * 80)
    print("  Arbitrage Asymmetry & Overpricing Dynamics:")
    print(f"    Macro Sentiment Index (I):  {receipt.market_sentiment_index:>+8.2f}σ (Standardized)")
    print(f"    Overpricing Hazard Score:   {receipt.asymmetric_overpricing_hazard:>8.1f} / 100")
    print(f"    Short Squeeze Vulnerability:{receipt.short_squeeze_vulnerability:>8.1f} / 100")
    print(f"    Severe Overpriced Drag:     {severe_str}")
    print(f"    Short Squeeze Powder Keg:   {squeeze_str}")
    print(f"    Projected Mispricing Drag:  {receipt.expected_asymmetry_alpha_pct:>+8.2f}% / year")
    print(f"    Arbitrage Asymmetry Regime: {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def q_factor_command(args: argparse.Namespace) -> None:
    """Evaluate Kewei Hou, Chen Xue & Lu Zhang (2015, 2020) q-Factor Investment Profile."""
    from src.analytics.q_factor import evaluate_q_factor_profile

    ticker = validate_ticker(args.ticker)
    roe = getattr(args, "roe", None)
    if roe is not None:
        roe = float(roe)
    inv = getattr(args, "investment_rate", None)
    if inv is None:
        inv = getattr(args, "asset_growth", None)
    if inv is not None:
        inv = float(inv)
    tobin = getattr(args, "tobin_q", None)
    if tobin is not None:
        tobin = float(tobin)

    try:
        receipt = evaluate_q_factor_profile(
            ticker=ticker,
            return_on_equity_pct=roe,
            investment_to_assets_pct=inv,
            tobin_q_proxy=tobin,
        )
    except Exception as ex:
        print(f"\nError: q-Factor evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    compounder_str = (
        "YES (High ROE + Conservative Investment)"
        if receipt.is_disciplined_compounder
        else "NO"
    )
    overinvestor_str = (
        "YES (Low/Negative ROE + Aggressive Asset Expansion)"
        if receipt.is_overinvestor_trap
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Hou, Xue & Zhang (2015) q-Factor Investment Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Market Capitalization:        ${receipt.market_cap:,.0f}")
    print("-" * 80)
    print("  Neoclassical Investment & Profitability Covariates:")
    print(f"    Return on Equity (ROE):     {receipt.return_on_equity_pct:>+8.1f}% (Marginal profitability)")
    print(f"    Investment-to-Assets (I/A): {receipt.investment_to_assets_pct:>+8.1f}% Ann (Asset growth rate)")
    print(f"    Tobin's q Proxy:            {receipt.tobin_q_proxy:>8.2f} (Market-to-book assets)")
    print(f"    Operating Cash Flow/Assets: {receipt.cash_flow_to_assets_pct:>+8.1f}%")
    print(f"    Profitability Score (ROE):  {receipt.profitability_score:>8.1f} / 100")
    print(f"    Investment Score (I/A):     {receipt.investment_score:>8.1f} / 100 (Lower = More Conservative)")
    print("-" * 80)
    print("  Hou-Xue-Zhang Factor Dynamics & Alpha Projections:")
    print(f"    Composite q-Alpha Score:    {receipt.q_alpha_score:>8.1f} / 100")
    print(f"    Disciplined Compounder:     {compounder_str}")
    print(f"    Over-Investment Trap:       {overinvestor_str}")
    print(f"    Expected q-Factor Alpha:    {receipt.expected_q_alpha_pct:>+8.2f}% / year")
    print(f"    Investment Factor Regime:   {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")


def accruals_command(args: argparse.Namespace) -> None:
    """Evaluate Richard G. Sloan (1996) Accrual Anomaly & Earnings Quality Decomposition."""
    from src.analytics.accrual_anomaly import evaluate_accrual_anomaly_profile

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

    try:
        receipt = evaluate_accrual_anomaly_profile(
            ticker=ticker,
            net_income=ni,
            operating_cash_flow=cfo,
            average_total_assets=assets,
        )
    except Exception as ex:
        print(f"\nError: Accrual anomaly evaluation failed: {ex}\n")
        return

    if getattr(args, "json", False):
        print(json.dumps(receipt.to_dict(), indent=2))
        return

    compounder_str = (
        "YES (High Cash Conversion & Persistent Earnings)"
        if receipt.is_cash_quality_compounder
        else "NO"
    )
    trap_str = (
        "YES (Aggressive Accrual Distortion Trap)"
        if receipt.is_accrual_trap
        else "NO"
    )

    print("\n" + "=" * 80)
    print("  NextOmni Stock: Richard G. Sloan (1996) Accrual Anomaly Engine")
    print("=" * 80)
    print(f"  Security / Ticker:            {receipt.ticker}")
    print(f"  Latest Price:                 ${receipt.latest_price:.2f}")
    print(f"  Average Total Assets:         ${receipt.average_total_assets:,.0f}")
    print("-" * 80)
    print("  Earnings Decomposition & Cash Conversion Covariates:")
    print(f"    Reported Net Income:        ${receipt.net_income:,.0f}")
    print(f"    Operating Cash Flow:        ${receipt.operating_cash_flow:,.0f}")
    print(f"    Total Accounting Accruals:  ${receipt.total_accruals:>+15,.0f} (Net Income - Cash Flow)")
    print(f"    Accruals / Assets (CFA):    {receipt.accrual_ratio_pct:>+8.2f}% (Normalized Accrual Ratio)")
    print(f"    Cash Flow / Net Income:     {receipt.cash_flow_to_net_income:>8.2f}x (Cash Conversion Multiplier)")
    print(f"    Earnings Quality Index:     {receipt.earnings_quality_index:>8.1f} / 100")
    print("-" * 80)
    print("  Sloan Accrual Fixation & Alpha Spread Dynamics:")
    print(f"    Cash Quality Compounder:    {compounder_str}")
    print(f"    Accrual Inflation Trap:     {trap_str}")
    print(f"    Expected Accrual Alpha:     {receipt.expected_accrual_alpha_pct:>+8.2f}% / year")
    print(f"    Earnings Quality Regime:    {receipt.regime}")
    print("-" * 80)
    print(f"  Audit Digest (HMAC):          {receipt.signature[:16]}... (Verified: {receipt.verify_integrity()})")
    print(f"  Summary: {receipt.summary}")
    print("=" * 80 + "\n")
