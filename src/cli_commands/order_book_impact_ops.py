"""Order-book impact, realized volatility, and jump-variation CLI commands for NextOmni Stock."""

import argparse

from src.data.db import get_observations


def bouchaud_propagator_command(args: argparse.Namespace) -> None:
    """Run Bouchaud, Gefen, Potters & Wyart (2004) Transient Market Impact Propagator Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.bouchaud_propagator_impact import (
        calculate_bouchaud_propagator,
        evaluate_bouchaud_propagator_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    max_lags = int(getattr(args, "lags", 15))

    df = get_observations(ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 30:
        receipt = evaluate_bouchaud_propagator_from_prices(
            prices=df["close"].tolist(),
            ticker=ticker,
            max_lags=max_lags,
        )
    else:
        rng = np.random.default_rng(42)
        syn_prices = 100.0 + np.cumsum(rng.normal(0, 0.05, size=200))
        syn_signs = np.where(rng.random(200) > 0.5, 1, -1)
        receipt = calculate_bouchaud_propagator(
            prices=syn_prices,
            signed_trades=syn_signs,
            ticker=ticker,
            max_lags=max_lags,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Bouchaud et al. (2004) Transient Market Impact Propagator Model")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Observations:       {receipt.sample_trades}")
    print(f"Propagator Decay (β):      {receipt.beta_propagator_decay:.4f}")
    print(f"Order Flow Memory (γ):     {receipt.gamma_order_flow:.4f}")
    print(f"Theoretical Balance β*:    {receipt.theoretical_beta_balance:.4f}  [(1 - γ) / 2]")
    print(f"Efficiency Balance Gap:    {receipt.efficiency_gap:.4f}")
    print(f"Instantaneous Impact (Γ₀): ${receipt.gamma_0_instantaneous:.6f}")
    print(f"Resilience Half-Life:      {receipt.resilience_half_life:.2f} trades")
    print(f"Permanent/Transient Ratio: {receipt.permanent_to_transient_ratio*100:.2f}%")
    print(f"Peak Response:             ${receipt.peak_response_dollar:.4f}")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def kyle_obizhaeva_command(args: argparse.Namespace) -> None:
    """Run Albert S. Kyle & Anna A. Obizhaeva (2016) Market Microstructure Invariance Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.kyle_obizhaeva_invariance import (
        calculate_kyle_obizhaeva_invariance,
        evaluate_kyle_obizhaeva_from_market_data,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    if df is not None and not df.empty and "close" in df.columns and "volume" in df.columns and len(df) >= 20:
        receipt = evaluate_kyle_obizhaeva_from_market_data(
            prices=df["close"].tolist(),
            volumes=df["volume"].tolist(),
            ticker=ticker,
            actual_spread_bps=getattr(args, "spread_bps", None),
        )
    else:
        price = float(getattr(args, "price", 100.0))
        volume = float(getattr(args, "volume", 1e8))
        volatility = float(getattr(args, "volatility", 0.02))
        receipt = calculate_kyle_obizhaeva_invariance(
            price=price,
            daily_volume_dollar=volume,
            daily_volatility=volatility,
            actual_spread_bps=getattr(args, "spread_bps", None),
            actual_trades=getattr(args, "trades", None),
            ticker=ticker,
            derivation_mode="PARAMETRIC_SYNTHETIC",
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Kyle & Obizhaeva (2016) Market Microstructure Invariance Scaling Laws")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Price:                     ${receipt.price:.2f}")
    print(f"Daily Dollar Volume:       ${receipt.daily_volume_dollar:,.2f}")
    print(f"Daily Volatility:          {receipt.daily_volatility*100:.2f}%")
    print(f"Business Risk Velocity W:  ${receipt.business_risk_w:,.2f}")
    print(f"Invariant Trades N*:       {receipt.invariant_trades_n:,.1f} trades/day")
    print(f"Invariant Bet Size Q*:     ${receipt.invariant_trade_size_dollar:,.2f}")
    print(f"Invariant Spread S*:       {receipt.invariant_spread_bps:.2f} bps")
    print(f"Invariant Market Depth D*: ${receipt.invariant_depth_dollar:,.2f}")
    print(f"Observed Spread:           {receipt.actual_spread_bps:.2f} bps")
    print(f"Friction Ratio:            {receipt.friction_ratio:.4f}x")
    print(f"Algorithmic Slicing:       {receipt.slicing_intensity:.4f}x")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def almgren_thum_command(args: argparse.Namespace) -> None:
    """Run Robert Almgren, Chee Thum, Emmanuel Hauptmann & Hong Li (2005) Metaorder Impact Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.almgren_thum_metaorder import (
        calculate_almgren_thum_impact,
        evaluate_almgren_thum_from_order,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    order_shares = float(getattr(args, "order_shares", 50000.0))
    horizon_days = float(getattr(args, "horizon_days", 1.0))
    risk_aversion = float(getattr(args, "risk_aversion", 1e-6))

    if df is not None and not df.empty and "close" in df.columns and "volume" in df.columns and len(df) >= 20:
        receipt = evaluate_almgren_thum_from_order(
            prices=df["close"].tolist(),
            volumes=df["volume"].tolist(),
            order_shares=order_shares,
            ticker=ticker,
            horizon_days=horizon_days,
            risk_aversion=risk_aversion,
        )
    else:
        price = float(getattr(args, "price", 100.0))
        adv = float(getattr(args, "adv", 1000000.0))
        volatility = float(getattr(args, "volatility", 0.02))
        receipt = calculate_almgren_thum_impact(
            price=price,
            order_shares=order_shares,
            adv_shares=adv,
            daily_volatility=volatility,
            horizon_days=horizon_days,
            risk_aversion=risk_aversion,
            ticker=ticker,
            derivation_mode="PARAMETRIC_SYNTHETIC",
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Almgren, Thum, Hauptmann & Li (2005) Metaorder Market Impact Engine")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Price:                     ${receipt.price:.2f}")
    print(f"Metaorder Size:            {receipt.order_shares:,.0f} shares ({receipt.order_shares/receipt.adv_shares*100:.2f}% ADV)")
    print(f"Average Daily Volume (V):  {receipt.adv_shares:,.0f} shares")
    print(f"Daily Volatility (σ):      {receipt.daily_volatility*100:.2f}%")
    print(f"Execution Horizon (T):     {receipt.horizon_days:.2f} trading days")
    print(f"Permanent Impact:          {receipt.permanent_impact_bps:.2f} bps")
    print(f"Temporary Impact:          {receipt.temporary_impact_bps:.2f} bps")
    print(f"Expected Shortfall (IS):   {receipt.expected_shortfall_bps:.2f} bps  (${receipt.expected_shortfall_dollar:,.2f})")
    print(f"Timing Risk Variance:      ${receipt.variance_shortfall_dollar:,.2f}")
    print(f"Optimal Horizon T*:        {receipt.optimal_horizon_days:.2f} trading days")
    print(f"Optimal Participation:     {receipt.optimal_participation_pct:.2f}% of ADV")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def farmer_patelli_command(args: argparse.Namespace) -> None:
    """Run J. Doyne Farmer, Paolo Patelli & Ilija I. Zovko (2005) Zero-Intelligence LOB Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.farmer_patelli_zovko_lob import (
        calculate_fpz_liquidity_profile,
        evaluate_fpz_from_order_book,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    price = float(df["close"].iloc[-1]) if (df is not None and not df.empty and "close" in df.columns) else float(getattr(args, "price", 100.0))

    bids_arg = getattr(args, "bid_depths", None)
    asks_arg = getattr(args, "ask_depths", None)

    if bids_arg and asks_arg:
        bids = [float(x.strip()) for x in bids_arg.split(",") if x.strip()]
        asks = [float(x.strip()) for x in asks_arg.split(",") if x.strip()]
        receipt = calculate_fpz_liquidity_profile(
            mid_price=price,
            bid_depths=bids,
            ask_depths=asks,
            actual_spread=getattr(args, "spread", None),
            ticker=ticker,
        )
    else:
        receipt = evaluate_fpz_from_order_book(
            mid_price=price,
            bid_depth_touch=float(getattr(args, "touch_bid", 250.0)),
            ask_depth_touch=float(getattr(args, "touch_ask", 200.0)),
            actual_spread=getattr(args, "spread", None),
            ticker=ticker,
            num_levels=int(getattr(args, "levels", 5)),
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Farmer, Patelli & Zovko (2005) Zero-Intelligence LOB Liquidity Profile")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Mid Price:                 ${receipt.mid_price:.2f}")
    print(f"Levels Analyzed:           {receipt.levels_analyzed}")
    print(f"Cumulative Depth Profile δ:{receipt.depth_exponent_delta:.4f}")
    print(f"Placement Density Exp μ:   {receipt.placement_exponent_mu:.4f}")
    print(f"Total Cumulative Depth:    {receipt.cumulative_depth_total:,.1f} shares")
    print(f"Touch Depth Share:         {receipt.touch_depth_ratio*100:.2f}%")
    print(f"ZI Equilibrium Spread:     {receipt.zi_equilibrium_spread_bps:.2f} bps")
    print(f"Actual Observed Spread:    {receipt.actual_spread_bps:.2f} bps")
    print(f"ZI Spread Friction Ratio:  {receipt.zi_spread_ratio:.4f}x")
    print(f"ZI Implied Volatility:     {receipt.zi_implied_volatility*100:.3f}%")
    print(f"Book Depth Elasticity:     {receipt.book_elasticity:.4f}")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def corsi_har_command(args: argparse.Namespace) -> None:
    """Run Fulvio Corsi (2009) Heterogeneous Autoregressive Realized Volatility Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.corsi_har_realized_volatility import (
        calculate_corsi_har_rv,
        evaluate_corsi_har_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    use_log = not getattr(args, "linear", False)

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 30:
        prices = df["close"].dropna().values
        receipt = evaluate_corsi_har_from_prices(
            prices=prices,
            ticker=ticker,
            use_log=use_log,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_rv = (0.16 / np.sqrt(252)) ** 2
        noise = np.random.lognormal(mean=0.0, sigma=0.4, size=100)
        rv_series = base_rv * noise
        receipt = calculate_corsi_har_rv(
            daily_rv_series=rv_series,
            ticker=ticker,
            use_log=use_log,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Fulvio Corsi (2009) Heterogeneous Autoregressive Realized Volatility (HAR-RV)")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Daily Component β_d:       {receipt.beta_daily:.4f}")
    print(f"Weekly Component β_w:      {receipt.beta_weekly:.4f}")
    print(f"Monthly Component β_m:     {receipt.beta_monthly:.4f}")
    print(f"Intercept α:               {receipt.intercept:.6f}")
    print(f"R-Squared (Fit):           {receipt.r_squared:.4f}")
    print(f"Cascade Persistence:       {receipt.persistence:.4f}")
    print(f"Volatility Half-Life:      {receipt.half_life_sessions:.1f} sessions")
    print(f"1-Day Forecast Ann. Vol:   {receipt.forecast_1d_ann_vol*100:.2f}%")
    print(f"5-Day Forecast Ann. Vol:   {receipt.forecast_5d_ann_vol*100:.2f}%")
    print(f"22-Day Forecast Ann. Vol:  {receipt.forecast_22d_ann_vol*100:.2f}%")
    print(f"Historical Mean Ann. Vol:  {receipt.historical_mean_ann_vol*100:.2f}%")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def andersen_har_j_command(args: argparse.Namespace) -> None:
    """Run Andersen, Bollerslev & Diebold (2007) HAR-RV-J Volatility & Jump Cascade Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.andersen_har_rv_jump import (
        calculate_andersen_har_rv_j,
        evaluate_har_j_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    use_log = not getattr(args, "linear", False)

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 35:
        prices = df["close"].dropna().values
        receipt = evaluate_har_j_from_prices(
            prices=prices,
            ticker=ticker,
            use_log=use_log,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_rv = (0.16 / np.sqrt(252)) ** 2
        noise = np.random.lognormal(mean=0.0, sigma=0.35, size=100)
        rv_series = base_rv * noise
        jumps = np.zeros(100)
        jumps[np.random.choice(100, 10, replace=False)] = 2.0 * base_rv
        receipt = calculate_andersen_har_rv_j(
            daily_rv=rv_series,
            daily_jumps=jumps,
            ticker=ticker,
            use_log=use_log,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Andersen, Bollerslev & Diebold (2007) HAR-RV-J Volatility & Jump Cascade")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Continuous Daily β_C(d):   {receipt.beta_continuous_daily:.4f}")
    print(f"Continuous Weekly β_C(w):  {receipt.beta_continuous_weekly:.4f}")
    print(f"Continuous Monthly β_C(m): {receipt.beta_continuous_monthly:.4f}")
    print(f"Jump Component β_J:        {receipt.beta_jump:.4f}")
    print(f"Intercept α:               {receipt.intercept:.6f}")
    print(f"R-Squared (Fit):           {receipt.r_squared:.4f}")
    print(f"Continuous Persistence:    {receipt.continuous_persistence:.4f}")
    print(f"Total Persistence:         {receipt.total_persistence:.4f}")
    print(f"Mean Jump Ratio J/RV:      {receipt.jump_ratio_mean*100:.2f}%")
    print(f"Jump Frequency:            {receipt.jump_frequency_pct:.1f}%")
    print(f"1-Day Forecast Ann. Vol:   {receipt.forecast_1d_ann_vol*100:.2f}%")
    print(f"5-Day Forecast Ann. Vol:   {receipt.forecast_5d_ann_vol*100:.2f}%")
    print(f"22-Day Forecast Ann. Vol:  {receipt.forecast_22d_ann_vol*100:.2f}%")
    print(f"Historical Mean Ann. Vol:  {receipt.historical_mean_ann_vol*100:.2f}%")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def patton_sheppard_command(args: argparse.Namespace) -> None:
    """Run Patton & Sheppard (2015) Realized Semivariance SHAR Volatility Asymmetry Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.patton_sheppard_realized_semivariance import (
        calculate_patton_sheppard_shar,
        evaluate_semivariance_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    use_log = not getattr(args, "linear", False)

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 35:
        prices = df["close"].dropna().values
        receipt = evaluate_semivariance_from_prices(
            prices=prices,
            ticker=ticker,
            use_log=use_log,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_rv = (0.16 / np.sqrt(252)) ** 2
        noise = np.random.lognormal(mean=0.0, sigma=0.35, size=100)
        rv_series = base_rv * noise
        downside_share = np.clip(np.random.beta(5.2, 4.8, size=100), 0.25, 0.75)
        rs_minus = rv_series * downside_share
        rs_plus = rv_series * (1.0 - downside_share)
        receipt = calculate_patton_sheppard_shar(
            daily_rv=rv_series,
            daily_rs_plus=rs_plus,
            daily_rs_minus=rs_minus,
            ticker=ticker,
            use_log=use_log,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Patton & Sheppard (2015) Realized Semivariance (Good/Bad Volatility)")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Good Volatility β⁺:        {receipt.beta_positive_semivar:.4f}")
    print(f"Bad Volatility β⁻:         {receipt.beta_negative_semivar:.4f}")
    print(f"Asymmetry Ratio β⁻/β⁺:     {receipt.asymmetry_ratio:.2f}x")
    print(f"Weekly RV β(w):            {receipt.beta_weekly_rv:.4f}")
    print(f"Monthly RV β(m):           {receipt.beta_monthly_rv:.4f}")
    print(f"Intercept α:               {receipt.intercept:.6f}")
    print(f"R-Squared (Fit):           {receipt.r_squared:.4f}")
    print(f"Total Persistence:         {receipt.total_persistence:.4f}")
    print(f"Downside Variance Share:   {receipt.downside_variance_share*100:.2f}%")
    print(f"Bad Vol Risk Premium:      +{receipt.bad_volatility_premium_bps:.1f} bps")
    print(f"1-Day Forecast Ann. Vol:   {receipt.forecast_1d_ann_vol*100:.2f}%")
    print(f"5-Day Forecast Ann. Vol:   {receipt.forecast_5d_ann_vol*100:.2f}%")
    print(f"22-Day Forecast Ann. Vol:  {receipt.forecast_22d_ann_vol*100:.2f}%")
    print(f"Historical Mean Ann. Vol:  {receipt.historical_mean_ann_vol*100:.2f}%")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def gatheral_rough_vol_command(args: argparse.Namespace) -> None:
    """Run Gatheral, Jaisson & Rosenbaum (2018) Rough Volatility & Hurst Parameter Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.gatheral_rough_volatility import (
        calculate_gatheral_rough_volatility,
        evaluate_rough_vol_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 40:
        prices = df["close"].dropna().values
        receipt = evaluate_rough_vol_from_prices(
            prices=prices,
            ticker=ticker,
            window=int(getattr(args, "window", 5)),
        )
    else:
        import numpy as np
        np.random.seed(42)
        white_noise = np.random.normal(0, 0.1, 150)
        kernel = np.array([(k + 1.0) ** (-0.35) for k in range(40)])
        log_vol = np.convolve(white_noise, kernel, mode="same")
        vol_series = 0.16 * np.exp(log_vol - np.mean(log_vol))
        receipt = calculate_gatheral_rough_volatility(
            volatility_series=vol_series,
            ticker=ticker,
            derivation_mode="FRACTIONAL_RIEMANN_LIOUVILLE_SYNTHETIC",
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Gatheral, Jaisson & Rosenbaum (2018) Rough Volatility (Hurst H < 1/2)")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Hurst Parameter H:         {receipt.hurst_exponent_h:.4f}")
    print(f"Hölder Regularity α:       {receipt.holder_regularity_alpha:.4f}")
    print(f"Structure Scaling ζ₁:      {receipt.zeta_q1:.4f}")
    print(f"Structure Scaling ζ₂:      {receipt.zeta_q2:.4f}")
    print(f"Scaling Law Fit R²:        {receipt.structure_function_r2:.4f}")
    print(f"Vol of Vol (ν):            {receipt.volatility_of_volatility_nu:.4f}")
    print(f"Mean Annualized Vol:       {receipt.mean_annualized_volatility*100:.2f}%")
    print(f"Sub-diffusive Rough:       {'YES (H < 0.5)' if receipt.hurst_exponent_h < 0.5 else 'NO (Diffusive/Persistent)'}")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def carr_wu_vrp_command(args: argparse.Namespace) -> None:
    """Run Carr & Wu (2009) Variance Risk Premium (VRP) & Variance Swap Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.carr_wu_variance_risk_premium import (
        calculate_carr_wu_vrp,
        evaluate_vrp_from_market_data,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    iv_arg = getattr(args, "iv", None)
    iv_val = float(iv_arg) if iv_arg is not None else None
    horizon = int(getattr(args, "horizon", 22))

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 30:
        prices = df["close"].dropna().values
        receipt = evaluate_vrp_from_market_data(
            prices=prices,
            implied_vol=iv_val,
            ticker=ticker,
            horizon_days=horizon,
        )
    else:
        receipt = calculate_carr_wu_vrp(
            implied_vol=iv_val if iv_val is not None else 0.20,
            realized_vol_forecast=float(getattr(args, "rv", 0.16)),
            ticker=ticker,
            horizon_days=horizon,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Carr & Wu (2009) Variance Risk Premium (VRP) & Variance Swap Engine")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Forecast Horizon:          {receipt.horizon_days} trading days")
    print(f"Implied Volatility (IV):   {receipt.implied_vol_ann*100:.2f}% (Variance: {receipt.implied_variance:.6f})")
    print(f"Realized Vol Forecast (RV):{receipt.realized_vol_forecast_ann*100:.2f}% (Variance: {receipt.realized_variance:.6f})")
    print(f"Volatility Spread (IV-RV): {receipt.volatility_spread_pts:+.2f} vol pts")
    print(f"Variance Risk Premium:     {receipt.variance_risk_premium:+.6f}")
    print(f"Log VRP (ln(IV²/RV²)):     {receipt.log_vrp:+.4f}")
    print(f"VRP Standardized Z-Score:  {receipt.vrp_zscore:+.2f}")
    print(f"Short Var Swap Exp. PnL:   {receipt.short_variance_swap_expected_pnl_pct:+.2f}%")
    print(f"BTZ Equity Return Alpha:   {receipt.expected_equity_excess_return_bps:+.1f} bps")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def mancini_threshold_command(args: argparse.Namespace) -> None:
    """Run Mancini (2009, 2011) Threshold Realized Variation & Jump Filter Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.mancini_threshold_variation import (
        calculate_mancini_threshold_variation,
        evaluate_mancini_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    threshold_c = float(getattr(args, "c", 3.0))
    varpi = float(getattr(args, "varpi", 0.49))

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 30:
        prices = df["close"].dropna().values
        receipt = evaluate_mancini_from_prices(
            prices=prices,
            ticker=ticker,
            threshold_c=threshold_c,
            varpi=varpi,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_price = 100.0
        daily_vol = 0.16 / np.sqrt(252.0)
        daily_rets = np.random.normal(0.0004, daily_vol, 90)
        daily_rets[45] = 0.055
        prices = base_price * np.exp(np.cumsum(daily_rets))
        receipt = evaluate_mancini_from_prices(
            prices=prices,
            ticker=ticker,
            threshold_c=threshold_c,
            varpi=varpi,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Mancini (2009, 2011) Threshold Realized Variation & Jump Filter")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Total Realized Var (RV):   {receipt.total_realized_variance:.6f} (Ann Vol: {receipt.annualized_total_vol*100:.2f}%)")
    print(f"Continuous Var (TRV):      {receipt.truncated_continuous_var:.6f} (Ann Vol: {receipt.annualized_continuous_vol*100:.2f}%)")
    print(f"Truncated Jump Var (TJ):   {receipt.truncated_jump_var:.6f}")
    print(f"Jump Variance Share:       {receipt.jump_variance_share*100:.2f}%")
    print(f"Jump Count (NJ):           {receipt.jump_count}")
    print(f"Consecutive Jumps:         {receipt.consecutive_jumps_detected}")
    print(f"Annualized Jump Intensity: {receipt.jump_arrival_intensity_ann:.1f} jumps/year")
    print(f"Threshold Cutoff:          {receipt.threshold_cutoff_bps:.1f} bps")
    print(f"Threshold Bipower (TBV):   {receipt.threshold_bipower_var:.6f}")
    print(f"Standard Bipower (BV):     {receipt.standard_bipower_var:.6f}")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def realized_kernel_command(args: argparse.Namespace) -> None:
    """Run Barndorff-Nielsen, Hansen, Lunde & Shephard (2008, 2011) Realized Kernel Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.realized_kernel import (
        calculate_realized_kernel,
        evaluate_realized_kernel_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    df = get_observations(ticker)

    bandwidth_arg = getattr(args, "bandwidth", None)
    bandwidth_h = int(bandwidth_arg) if bandwidth_arg is not None and bandwidth_arg > 0 else None

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 20:
        prices = df["close"].dropna().values
        receipt = evaluate_realized_kernel_from_prices(
            prices=prices,
            ticker=ticker,
            bandwidth_h=bandwidth_h,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_price = 100.0
        daily_vol = 0.16 / np.sqrt(252.0)
        daily_rets = np.random.normal(0.0004, daily_vol, 60)
        noise = np.random.normal(0.0, 0.0015, 60)
        prices = base_price * np.exp(np.cumsum(daily_rets) + noise)
        receipt = evaluate_realized_kernel_from_prices(
            prices=prices,
            ticker=ticker,
            bandwidth_h=bandwidth_h,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Barndorff-Nielsen et al. (2008, 2011) Flat-Top Parzen Realized Kernel")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Raw Realized Var (RV):     {receipt.raw_realized_variance:.6f} (Ann Vol: {receipt.annualized_raw_vol*100:.2f}%)")
    print(f"Realized Kernel Var (K):   {receipt.realized_kernel_variance:.6f} (Ann Vol: {receipt.annualized_kernel_vol*100:.2f}%)")
    print(f"Noise Variance (omega^2):  {receipt.noise_variance:.8f}")
    print(f"Noise-to-Signal Ratio (xi):{receipt.noise_to_signal_ratio:.4f}")
    print(f"Integrated Quarticity (IQ):{receipt.integrated_quarticity:.6f}")
    print(f"Optimal Bandwidth (H*):    {receipt.optimal_bandwidth} lags")
    print(f"Noise Bias Correction:     {receipt.noise_bias_correction_pct:+.2f}%")
    print(f"Kernel Weight Function:    {receipt.kernel_function}")
    print(f"Noise Impact Regime:       {receipt.noise_regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256 Signature:     {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def harq_volatility_command(args: argparse.Namespace) -> None:
    """Run Bollerslev, Patton & Quaedvlieg (2016) HARQ Volatility Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.bollerslev_harq_volatility import (
        evaluate_harq_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    try:
        df = get_observations(ticker)
    except Exception:
        df = None

    is_full_harq_f = getattr(args, "full_harq", False)

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 35:
        prices = df["close"].dropna().values
        receipt = evaluate_harq_from_prices(
            prices=prices,
            ticker=ticker,
            is_full_harq_f=is_full_harq_f,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_price = 100.0
        daily_vol = 0.16 / np.sqrt(252.0)
        daily_rets = np.random.normal(0.0004, daily_vol, 90)
        vol_regime = np.ones(90)
        vol_regime[30:50] = 2.5
        daily_rets = daily_rets * vol_regime
        prices = base_price * np.exp(np.cumsum(daily_rets))
        receipt = evaluate_harq_from_prices(
            prices=prices,
            ticker=ticker,
            is_full_harq_f=is_full_harq_f,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Bollerslev, Patton & Quaedvlieg (2016) HARQ Realized Quarticity Engine")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Model Variant:             {'HARQ-F (Full Multi-Frequency)' if receipt.is_full_harq_f else 'HARQ (Daily Attenuation)'}")
    print(f"Constant (beta_0):         {receipt.beta_0:.6f}")
    print(f"Baseline Daily (beta_d):   {receipt.beta_daily:.4f}")
    print(f"Quarticity Int (beta_dQ):  {receipt.beta_daily_quarticity:.4f}")
    print(f"Weekly Lag (beta_w):       {receipt.beta_weekly:.4f}")
    print(f"Monthly Lag (beta_m):      {receipt.beta_monthly:.4f}")
    if receipt.is_full_harq_f:
        print(f"Weekly Quarticity (beta_wQ):{receipt.beta_weekly_quarticity:.4f}")
        print(f"Monthly Quarticity (beta_mQ):{receipt.beta_monthly_quarticity:.4f}")
    print(f"Effective Daily Beta:      {receipt.effective_daily_persistence:.4f}")
    print(f"Attenuation Damping:       {receipt.attenuation_effect_pct:.1f}%")
    print(f"HARQ R^2:                  {receipt.r_squared_harq:.4f} (Baseline HAR: {receipt.r_squared_standard_har:.4f})")
    print(f"R^2 Improvement:           {receipt.r_squared_improvement_pct:+.2f}%")
    print(f"1-Day Ahead Ann Vol:       {receipt.forecast_1d_ann_vol*100:.2f}%")
    print(f"5-Day Ahead Ann Vol:       {receipt.forecast_5d_ann_vol*100:.2f}%")
    print(f"22-Day Ahead Ann Vol:      {receipt.forecast_22d_ann_vol*100:.2f}%")
    print(f"Attenuation Regime:        {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256 Signature:     {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def christensen_preaveraging_command(args: argparse.Namespace) -> None:
    """Run Christensen, Oomen & Podolskij (2014) Pre-averaging Realized Volatility & Jump Test."""
    import json
    from dataclasses import asdict
    from src.analytics.christensen_preaveraging_jumps import (
        evaluate_preaveraging_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    try:
        df = get_observations(ticker)
    except Exception:
        df = None

    theta = float(getattr(args, "theta", 0.8))

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 30:
        prices = df["close"].dropna().values
        receipt = evaluate_preaveraging_from_prices(
            prices=prices,
            ticker=ticker,
            theta=theta,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_price = 100.0
        daily_vol = 0.16 / np.sqrt(252.0)
        daily_rets = np.random.normal(0.0004, daily_vol, 80)
        noise = np.random.normal(0.0, 0.001, 80)
        daily_rets[40] += 0.045
        prices = base_price * np.exp(np.cumsum(daily_rets) + noise)
        receipt = evaluate_preaveraging_from_prices(
            prices=prices,
            ticker=ticker,
            theta=theta,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Christensen, Oomen & Podolskij (2014) Pre-averaging Realized Jump Test")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Pre-averaged Var (PRV):    {receipt.preaveraged_realized_var:.6f} (Ann Vol: {receipt.annualized_total_vol*100:.2f}%)")
    print(f"Continuous Var (PBV):      {receipt.preaveraged_continuous_var:.6f} (Ann Vol: {receipt.annualized_continuous_vol*100:.2f}%)")
    print(f"Jump Variance (PJ):        {receipt.preaveraged_jump_var:.6f}")
    print(f"Raw Realized Var (RV):     {receipt.raw_realized_var:.6f}")
    print(f"Noise Variance (omega^2):  {receipt.noise_variance_estimate:.8f}")
    print(f"Jump Ratio:                {receipt.jump_ratio*100:.2f}%")
    print(f"Jump Test Z-Score:         {receipt.jump_test_z_score:.4f}")
    print(f"Jump Detected (p<0.01):    {'YES (Significant Discontinuity)' if receipt.is_jump_detected else 'NO (Continuous Diffusion)'}")
    print(f"Pre-averaging Window (k):  {receipt.block_size_k} bars (theta={receipt.tuning_theta})")
    print(f"Noise Impact Regime:       {receipt.noise_regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256 Signature:     {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def aitsahalia_jumps_command(args: argparse.Namespace) -> None:
    """Run Aït-Sahalia & Jacod (2009) Power Variation Ratio Jump Test."""
    import json
    from dataclasses import asdict
    from src.analytics.aitsahalia_jacod_jumps import (
        evaluate_aitsahalia_from_prices,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    try:
        df = get_observations(ticker)
    except Exception:
        df = None

    p = float(getattr(args, "p", 4.0))
    k = int(getattr(args, "k", 2))

    if df is not None and not df.empty and "close" in df.columns and len(df["close"].dropna()) >= 30:
        prices = df["close"].dropna().values
        receipt = evaluate_aitsahalia_from_prices(
            prices=prices,
            ticker=ticker,
            p=p,
            k=k,
        )
    else:
        import numpy as np
        np.random.seed(42)
        base_price = 100.0
        daily_vol = 0.16 / np.sqrt(252.0)
        daily_rets = np.random.normal(0.0004, daily_vol, 90)
        daily_rets[45] += 0.055
        prices = base_price * np.exp(np.cumsum(daily_rets))
        receipt = evaluate_aitsahalia_from_prices(
            prices=prices,
            ticker=ticker,
            p=p,
            k=k,
        )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Aït-Sahalia & Jacod (2009) Power Variation Ratio Jump Test")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Sessions:           {receipt.sample_sessions}")
    print(f"Test Ratio S(p={receipt.power_p}, k={receipt.subsample_k}):     {receipt.test_ratio_s:.4f}")
    print(f"Continuous Null Target:    {receipt.continuous_null_target:.4f} (k^(p/2 - 1))")
    print(f"Jump Alternative Target:   {receipt.jump_alternative_target:.4f}")
    print(f"Test Statistic (T_n):      {receipt.standardized_test_stat:.4f}")
    print(f"P-Value (H_0: Continuous): {receipt.p_value:.4f}")
    print(f"Jump Detected (alpha=0.05):{'YES (Discontinuous Poisson Jumps)' if receipt.is_jump_detected else 'NO (Continuous Brownian Path)'}")
    print(f"Fine Power Var B(p, Delta):{receipt.high_freq_power_var:.8f}")
    print(f"Coarse Power Var B(p, k*D):{receipt.coarse_freq_power_var:.8f}")
    print(f"Annualized Realized Vol:   {receipt.annualized_realized_vol*100:.2f}%")
    print(f"Path Regime:               {receipt.path_regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256 Signature:     {receipt.hmac_signature[:16]}...")
    print("=" * 72)
