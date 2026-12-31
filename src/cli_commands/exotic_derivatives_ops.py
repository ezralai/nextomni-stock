"""Exotic derivatives, high-frequency microstructure, and limit-order-book CLI commands for NextOmni Stock."""

import argparse

from src.data.db import get_observations


def dupire_vol_command(args: argparse.Namespace) -> None:
    """Run Bruno Dupire (1994) Non-Parametric Local Volatility Surface Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.dupire_local_volatility import (
        calculate_dupire_local_volatility,
        persist_dupire_record,
    )

    receipt = calculate_dupire_local_volatility(
        spot_price=args.spot,
        strike_price=args.strike,
        time_to_maturity=args.ttm,
        risk_free_rate=args.rf,
        dividend_yield=args.div,
        atm_vol=args.vol,
        skew_slope=args.skew,
        vol_of_vol=args.vol_of_vol,
        ticker=args.ticker,
    )
    persist_dupire_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Bruno Dupire (1994) Local Volatility Surface [{receipt.ticker}]"
        f"\n  Spot=${receipt.spot_price:.2f} | Strike=${receipt.strike_price:.2f} | T={receipt.time_to_maturity:.2f}y | rf={receipt.risk_free_rate*100:.2f}% | q={receipt.dividend_yield*100:.2f}%"
        f"\n  Local Vol σ_loc={receipt.local_vol*100:.2f}% | Implied Vol σ_imp={receipt.implied_vol*100:.2f}% | Ratio={receipt.local_implied_ratio:.3f}x"
        f"\n  dC/dT={receipt.dC_dT:.6f} | d²C/dK²={receipt.d2C_dK2:.8f} | RND Density ϕ(K)={receipt.risk_neutral_density:.5f}"
        f"\n  Arbitrage Checks: Calendar={receipt.calendar_arbitrage_free} | Butterfly={receipt.butterfly_arbitrage_free}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def bates_opt_command(args: argparse.Namespace) -> None:
    """Run David S. Bates (1996) Stochastic Volatility Jump-Diffusion Option Pricing."""
    import json
    from dataclasses import asdict
    from src.analytics.bates_jump_diffusion import (
        calculate_bates_option_price,
        persist_bates_record,
    )

    receipt = calculate_bates_option_price(
        spot_price=args.spot,
        strike_price=args.strike,
        time_to_maturity=args.ttm,
        risk_free_rate=args.rf,
        dividend_yield=args.div,
        v0=args.v0,
        kappa=args.kappa,
        theta=args.theta,
        sigma_v=args.sigma_v,
        rho=args.rho,
        lambda_jump=args.lambda_jump,
        mu_jump=args.mu_jump,
        sigma_jump=args.sigma_jump,
        ticker=args.ticker,
    )
    persist_bates_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ David S. Bates (1996) SVJ Option Pricing [{receipt.ticker}]"
        f"\n  Spot=${receipt.spot_price:.2f} | Strike=${receipt.strike_price:.2f} | T={receipt.time_to_maturity:.2f}y | rf={receipt.risk_free_rate*100:.2f}% | q={receipt.dividend_yield*100:.2f}%"
        f"\n  Bates Call=${receipt.bates_call_price:.4f} | Bates Put=${receipt.bates_put_price:.4f} | Heston Call=${receipt.heston_benchmark_call:.4f}"
        f"\n  Jump Contribution=${receipt.jump_contribution:+.4f} | Feller Ratio={receipt.feller_ratio:.2f}x ({'Satisfied' if receipt.feller_satisfied else 'Violated'})"
        f"\n  SV: V0={receipt.v0:.4f}, κ={receipt.kappa:.2f}, θ={receipt.theta:.4f}, σ_v={receipt.sigma_v:.2f}, ρ={receipt.rho:+.2f}"
        f"\n  Jumps: λ={receipt.lambda_jump:.2f}, μ_J={receipt.mu_jump:+.2f}, σ_J={receipt.sigma_jump:.2f} | Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def cgarch_command(args: argparse.Namespace) -> None:
    """Run Robert F. Engle & Gary G.J. Lee (1999) Component GARCH Two-Scale Volatility Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.component_garch import (
        calculate_component_garch,
        evaluate_component_garch_profile,
        persist_component_garch_record,
    )
    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 25:
        prices = df["close"].values
        receipt = evaluate_component_garch_profile(
            prices,
            ticker=args.ticker,
            omega=args.omega,
            rho=args.rho,
            phi=args.phi,
            alpha=args.alpha,
            beta=args.beta,
        )
    else:
        np.random.seed(42)
        sim_returns = np.random.normal(0.0004, 0.012, size=150)
        receipt = calculate_component_garch(
            sim_returns,
            omega=args.omega or 0.0001,
            rho=args.rho,
            phi=args.phi,
            alpha=args.alpha,
            beta=args.beta,
            ticker=args.ticker,
        )
    persist_component_garch_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Engle & Lee (1999) Component GARCH Two-Scale Volatility [{receipt.ticker}]"
        f"\n  Sample N={receipt.sample_size} | Total Vol={receipt.latest_total_vol*100:.2f}% | Permanent Vol={receipt.latest_permanent_vol*100:.2f}%"
        f"\n  Transitory Half-Life={receipt.transitory_half_life:.1f}d | Permanent Half-Life={receipt.permanent_half_life:.1f}d"
        f"\n  Parameters: ω={receipt.omega:.6f}, ρ={receipt.rho:.4f}, φ={receipt.phi:.4f}, α={receipt.alpha:.4f}, β={receipt.beta:.4f}"
        f"\n  Log-Likelihood={receipt.log_likelihood:.2f} | AIC={receipt.aic:.2f} | Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def huang_stoll_command(args: argparse.Namespace) -> None:
    """Run Roger D. Huang & Hans R. Stoll (1997) Three-Way Spread Decomposition."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.huang_stoll_spread import (
        calculate_huang_stoll_decomposition,
        evaluate_huang_stoll_from_prices,
        persist_huang_stoll_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 32:
        receipt = evaluate_huang_stoll_from_prices(df["close"].values, ticker=args.ticker)
    else:
        np.random.seed(42)
        n = 150
        q = np.ones(n)
        for t in range(1, n):
            q[t] = q[t - 1] if np.random.rand() < 0.60 else -q[t - 1]
        s_half = (args.spread * 100.0 / 10000.0) / 2.0
        alpha_val = args.alpha
        beta_val = args.beta
        gamma_val = max(0.0, 1.0 - alpha_val - beta_val)
        dp = np.zeros(n)
        dp[2:] = s_half * q[2:] - gamma_val * s_half * q[1:-1] - beta_val * s_half * q[:-2] + np.random.normal(0, 0.001, size=n - 2)
        receipt = calculate_huang_stoll_decomposition(dp, q, ticker=args.ticker, reference_price=100.0)
    persist_huang_stoll_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Huang & Stoll (1997) Three-Way Spread Decomposition [{receipt.ticker}]"
        f"\n  Effective Spread={receipt.effective_spread_bps:.2f} bps | Sample N={receipt.sample_size}"
        f"\n  Adverse Selection (α)={receipt.adverse_selection_pct*100:.1f}% ({receipt.adverse_spread_bps:.2f} bps)"
        f"\n  Inventory Holding (β)={receipt.inventory_holding_pct*100:.1f}% ({receipt.inventory_spread_bps:.2f} bps)"
        f"\n  Order Processing (γ)={receipt.order_processing_pct*100:.1f}% ({receipt.processing_spread_bps:.2f} bps)"
        f"\n  Trade Continuation Prob π={receipt.trade_continuation_prob*100:.1f}% | R²={receipt.r_squared:.3f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def ekop_pin_command(args: argparse.Namespace) -> None:
    """Run David Easley et al. (1996) EKOP Probability of Informed Trading (PIN) Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.ekop_pin import (
        calculate_ekop_pin,
        evaluate_ekop_pin_from_trades,
        persist_ekop_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 20:
        receipt = evaluate_ekop_pin_from_trades(df["close"].values, ticker=args.ticker)
    else:
        receipt = calculate_ekop_pin(
            alpha=args.alpha,
            delta=args.delta,
            mu=args.mu,
            epsilon=args.epsilon,
            ticker=args.ticker,
        )
    persist_ekop_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ David Easley et al. (1996) EKOP PIN Microstructure [{receipt.ticker}]"
        f"\n  Probability of Informed Trading (PIN)={receipt.pin*100:.2f}% | Sample N={receipt.sample_size}"
        f"\n  Info Event Prob (α)={receipt.alpha*100:.1f}% | Bad News Prob (δ)={receipt.delta*100:.1f}%"
        f"\n  Informed Intensity μ={receipt.mu:.1f} | Uninformed Intensity ε={receipt.epsilon:.1f}"
        f"\n  Informed Share={receipt.informed_order_share*100:.1f}% | Daily Turnover={receipt.daily_order_turnover:.1f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def mrr_command(args: argparse.Namespace) -> None:
    """Run Madhavan, Richardson & Roomans (1997) MRR Microstructure Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.mrr_microstructure import (
        calculate_mrr_microstructure,
        evaluate_mrr_from_prices,
        persist_mrr_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 32:
        receipt = evaluate_mrr_from_prices(df["close"].values, ticker=args.ticker)
    else:
        np.random.seed(42)
        n = 150
        rho_val = (args.autocorr + 1.0) / 2.0
        x = np.ones(n)
        for t in range(1, n):
            x[t] = x[t - 1] if np.random.rand() < rho_val else -x[t - 1]
        s_half = (args.spread * 100.0 / 10000.0) / 2.0
        theta_val = s_half * args.theta_ratio
        phi0_val = max(0.0, s_half - theta_val)
        dp = np.zeros(n)
        dp[1:] = (theta_val + phi0_val) * x[1:] - (args.autocorr * theta_val + phi0_val) * x[:-1] + np.random.normal(0, 0.001, size=n - 1)
        receipt = calculate_mrr_microstructure(dp, x, ticker=args.ticker, reference_price=100.0)
    persist_mrr_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Madhavan, Richardson & Roomans (1997) MRR Microstructure [{receipt.ticker}]"
        f"\n  Effective Spread={receipt.effective_spread_bps:.2f} bps | Sample N={receipt.sample_size}"
        f"\n  Information Asymmetry Impact θ=${receipt.theta_dollar:.4f} ({receipt.adverse_selection_ratio*100:.1f}%)"
        f"\n  Order Processing Friction φ0=${receipt.phi0_dollar:.4f} ({receipt.order_processing_ratio*100:.1f}%)"
        f"\n  Order Autocorrelation φ={receipt.order_autocorrelation_phi:+.3f} (Continuation ρ={receipt.continuation_prob_rho*100:.1f}%) | R²={receipt.r_squared:.3f}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def hasbrouck_gibbs_command(args: argparse.Namespace) -> None:
    """Run Joel Hasbrouck (2009) Bayesian Gibbs Sampler Effective Spread Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.hasbrouck_gibbs_spread import (
        run_hasbrouck_gibbs,
        persist_hasbrouck_gibbs_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 20:
        prices = df["close"].values
    else:
        np.random.seed(args.seed)
        n = 150
        u = np.random.normal(0, 0.10, size=n)
        m = 100.0 + np.cumsum(u)
        q = np.random.choice([-1.0, 1.0], size=n)
        c_true = (args.spread * 100.0 / 10000.0) / 2.0
        prices = m + c_true * q

    receipt = run_hasbrouck_gibbs(
        prices=prices,
        iterations=args.iterations,
        burn_in=args.burn_in,
        seed=args.seed,
        ticker=args.ticker,
    )
    persist_hasbrouck_gibbs_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    roll_str = "⚠️ Positive Cov (Roll Failed)" if receipt.positive_autocovariance_flag else f"${receipt.roll_spread_dollar:.4f}"
    print(
        f"\n🎲 Joel Hasbrouck (2009) Bayesian Gibbs Sampler Effective Spread [{receipt.ticker}]"
        f"\n  Effective Spread=${receipt.effective_spread_dollar:.4f} ({receipt.effective_spread_bps:.2f} bps)"
        f"\n  Posterior Half-Spread c=${receipt.posterior_c_mean:.4f} ± {receipt.posterior_c_std:.4f}"
        f"\n  Benchmark Roll (1984) Spread={roll_str}"
        f"\n  Fundamental Volatility σ_u=${receipt.posterior_sigma_u:.4f} | Sample N={receipt.sample_size}"
        f"\n  MCMC Iterations={receipt.iterations} (Burn-in={receipt.burn_in}) | Regime={receipt.regime}"
        f"\n  HMAC={receipt.hmac_signature[:16]}..."
    )


def gkn_command(args: argparse.Namespace) -> None:
    """Run Thomas J. George, Gautam Kaul & M. Nimalendran (1991) GKN Spread Decomposition."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.gkn_spread_decomposition import (
        calculate_gkn_spread,
        persist_gkn_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 15:
        prices = df["close"].values
        receipt = calculate_gkn_spread(prices, ticker=args.ticker)
    else:
        np.random.seed(args.seed)
        n = 150
        u = np.random.normal(0, 0.001, size=n)
        m = 100.0 * np.exp(np.cumsum(u))
        q = np.random.choice([-1.0, 1.0], size=n)
        s0_prop = (args.spread * 100.0 / 10000.0) / 100.0
        p = m * (1.0 + 0.5 * s0_prop * q)
        receipt = calculate_gkn_spread(p, quote_midpoints=m, ticker=args.ticker)

    persist_gkn_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚖️ George, Kaul & Nimalendran (1991) GKN Spread Decomposition [{receipt.ticker}]"
        f"\n  Effective Spread={receipt.total_effective_spread_bps:.2f} bps | Sample N={receipt.sample_size}"
        f"\n  Order Processing Friction s₀={receipt.order_processing_spread_bps:.2f} bps ({receipt.order_processing_ratio*100:.1f}%)"
        f"\n  Adverse Selection Impact sᵢ={receipt.adverse_selection_spread_bps:.2f} bps ({receipt.adverse_selection_ratio*100:.1f}%)"
        f"\n  Naive Roll Benchmark={receipt.roll_spread_bps:.2f} bps | Roll Bias Corrected={receipt.roll_bias_bps:+.2f} bps"
        f"\n  Expected Return Autocovariance={receipt.expected_return_autocovariance:.6e} | Derivation Mode={receipt.derivation_mode}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def glosten_harris_command(args: argparse.Namespace) -> None:
    """Run Lawrence R. Glosten & Lawrence E. Harris (1988) Trade-Size Dependent Spread Decomposition."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.glosten_harris_spread import (
        calculate_glosten_harris_spread,
        evaluate_glosten_harris_from_prices,
        persist_glosten_harris_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 20:
        prices = df["close"].values
        volumes = df["volume"].values if "volume" in df.columns else None
        receipt = evaluate_glosten_harris_from_prices(
            prices=prices,
            volumes=volumes,
            ticker=args.ticker,
            benchmark_volume=args.benchmark_volume,
        )
    else:
        np.random.seed(args.seed)
        n = 150
        q = np.random.choice([-1.0, 1.0], size=n)
        v = np.random.uniform(0.5, 3.0, size=n)
        dq = q[1:] - q[:-1]
        dqv = (q[1:] * v[1:]) - (q[:-1] * v[:-1])
        c0_val = 0.05
        c1_val = 0.02
        z0_val = 0.04
        z1_val = 0.03
        dp = c0_val * dq + c1_val * dqv + z0_val * q[1:] + z1_val * (q[1:] * v[1:]) + np.random.normal(0, 0.005, size=n - 1)
        receipt = calculate_glosten_harris_spread(
            price_changes=dp,
            trade_indicators=q,
            trade_volumes=v,
            ticker=args.ticker,
            reference_price=100.0,
            benchmark_volume=args.benchmark_volume,
        )

    persist_glosten_harris_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n📦 Glosten & Harris (1988) Trade-Size Dependent Spread Decomposition [{receipt.ticker}]"
        f"\n  Effective Spread=${receipt.effective_spread_dollar:.4f} ({receipt.effective_spread_bps:.2f} bps) at V={receipt.benchmark_volume:.1f}"
        f"\n  Transitory Friction Spread=${receipt.transitory_spread_dollar:.4f} ({receipt.order_processing_ratio*100:.1f}%)"
        f"\n  Adverse Selection Spread=${receipt.adverse_spread_dollar:.4f} ({receipt.adverse_selection_ratio*100:.1f}%)"
        f"\n  Fixed Components: c₀=${receipt.c0_fixed_transitory:.4f} | z₀=${receipt.z0_fixed_adverse:.4f}"
        f"\n  Variable Components: c₁=${receipt.c1_variable_transitory:.4f} | z₁=${receipt.z1_variable_adverse:.4f}"
        f"\n  Model Fit R²={receipt.r_squared:.3f} | Sample N={receipt.sample_size} | Mode={receipt.derivation_mode}"
        f"\n  Regime={receipt.regime} | HMAC={receipt.hmac_signature[:16]}..."
    )


def lot_command(args: argparse.Namespace) -> None:
    """Run David A. Lesmond, Joseph P. Ogden & Charles A. Trzcinka (1999) LOT Transaction Cost Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.lesmond_ogden_trzcinka_spread import (
        calculate_lot_spread,
        evaluate_lot_from_prices,
        persist_lot_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 26:
        prices = df["close"].values
        receipt = evaluate_lot_from_prices(stock_prices=prices, ticker=args.ticker)
    else:
        np.random.seed(args.seed)
        n = 150
        r_m = np.random.normal(0.0004, 0.010, size=n)
        e = np.random.normal(0.0, 0.012, size=n)
        r_star = 1.10 * r_m + e
        a1_val = -0.0050
        a2_val = 0.0060
        r_obs = np.zeros(n)
        for t in range(n):
            if r_star[t] < a1_val:
                r_obs[t] = r_star[t] - a1_val
            elif r_star[t] > a2_val:
                r_obs[t] = r_star[t] - a2_val
            else:
                r_obs[t] = 0.0
        receipt = calculate_lot_spread(
            stock_returns=r_obs,
            market_returns=r_m,
            ticker=args.ticker,
            derivation_mode="SYNTHETIC_FALLBACK",
        )

    persist_lot_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🎯 Lesmond, Ogden & Trzcinka (1999) LOT Transaction Costs [{receipt.ticker}]"
        f"\n  Round-Trip Spread={receipt.round_trip_spread_bps:.2f} bps ({receipt.round_trip_spread_pct*100:.3f}%) | Sample N={receipt.sample_size}"
        f"\n  Buy Cost Threshold α₂=+{receipt.buy_cost_bps:.2f} bps | Sell Cost Threshold |α₁|=-{receipt.sell_cost_bps:.2f} bps"
        f"\n  Zero-Return Days={receipt.zero_return_count} ({receipt.zero_return_frequency*100:.1f}%)"
        f"\n  Market Beta={receipt.market_beta:.2f} | Idiosyncratic Risk σ={receipt.idiosyncratic_sigma*100:.2f}% | Log-Likelihood={receipt.log_likelihood:.2f}"
        f"\n  Regime={receipt.regime} | Mode={receipt.derivation_mode} | HMAC={receipt.hmac_signature[:16]}..."
    )


def fht_command(args: argparse.Namespace) -> None:
    """Run Kingsley Y. L. Fong, Craig W. Holden & Charles A. Trzcinka (2017) FHT Closed-Form Spread Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.fht_closed_form_spread import (
        calculate_fht_spread,
        evaluate_fht_from_prices,
        persist_fht_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 15:
        prices = df["close"].values
        receipt = evaluate_fht_from_prices(prices=prices, ticker=args.ticker)
    else:
        np.random.seed(args.seed)
        n = 150
        r = np.random.normal(0.0002, 0.012, size=n)
        n_zeros = int(n * args.zero_ratio)
        if n_zeros > 0:
            zero_idx = np.random.choice(n, size=n_zeros, replace=False)
            r[zero_idx] = 0.0
        receipt = calculate_fht_spread(
            stock_returns=r,
            ticker=args.ticker,
            derivation_mode="SYNTHETIC_FALLBACK",
        )

    persist_fht_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⚡ Fong, Holden & Trzcinka (2017) FHT Closed-Form Spread [{receipt.ticker}]"
        f"\n  Effective Spread={receipt.effective_spread_bps:.2f} bps ({receipt.effective_spread_pct*100:.3f}%) | Half-Spread c={receipt.half_spread_bps:.2f} bps"
        f"\n  Zero-Return Days={receipt.zero_return_count} ({receipt.zero_return_frequency*100:.1f}%) | Probit Quantile Φ⁻¹={receipt.probit_quantile:.4f}"
        f"\n  Return Volatility σ={receipt.return_volatility_pct:.2f}% | Benchmark Roll Spread={receipt.roll_spread_bps:.2f} bps"
        f"\n  Regime={receipt.regime} | Mode={receipt.derivation_mode} | Sample N={receipt.sample_size}"
        f"\n  HMAC={receipt.hmac_signature[:16]}..."
    )


def acd_command(args: argparse.Namespace) -> None:
    """Run Robert F. Engle & Jeffrey R. Russell (1998) ACD Duration Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.autoregressive_conditional_duration import (
        calculate_acd_model,
        evaluate_acd_from_prices,
        persist_acd_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 25:
        prices = df["close"].values
        volumes = df["volume"].values if "volume" in df.columns else None
        receipt = evaluate_acd_from_prices(prices=prices, volumes=volumes, ticker=args.ticker)
    else:
        np.random.seed(args.seed)
        n = 150
        omega_val = 0.25
        alpha_val = 0.12
        beta_val = 0.76
        x = np.empty(n)
        psi = np.empty(n)
        psi[0] = omega_val / (1.0 - alpha_val - beta_val)
        eps = np.random.exponential(scale=1.0, size=n)
        x[0] = psi[0] * eps[0]
        for i in range(1, n):
            psi[i] = omega_val + alpha_val * x[i - 1] + beta_val * psi[i - 1]
            x[i] = psi[i] * eps[i]
        receipt = calculate_acd_model(
            durations=x,
            ticker=args.ticker,
            derivation_mode="SYNTHETIC_FALLBACK",
        )

    persist_acd_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n⏱️ Engle & Russell (1998) ACD Duration Engine [{receipt.ticker}]"
        f"\n  Trading Speed Ratio={receipt.trading_speed_ratio:.2f}x | Hazard Rate={receipt.current_hazard_rate:.4f} /period"
        f"\n  Duration Persistence (α+β)={receipt.persistence:.4f} | Shock Half-Life={receipt.half_life_shocks:.1f} periods"
        f"\n  Parameters: ω={receipt.omega:.6f} | α={receipt.alpha:.4f} | β={receipt.beta:.4f}"
        f"\n  Mean Duration={receipt.mean_duration:.3f} | Current Cond Duration={receipt.current_conditional_duration:.3f}"
        f"\n  Regime={receipt.regime} | Mode={receipt.derivation_mode} | Sample N={receipt.sample_size}"
        f"\n  HMAC={receipt.hmac_signature[:16]}..."
    )


def avellaneda_stoikov_command(args: argparse.Namespace) -> None:
    """Run Marco Avellaneda & Sasha Stoikov (2008) Optimal Market Making Engine."""
    import json
    from dataclasses import asdict
    import numpy as np
    from src.analytics.avellaneda_stoikov_market_making import (
        calculate_avellaneda_stoikov,
        evaluate_avellaneda_stoikov_from_prices,
        persist_as_record,
    )

    df = get_observations(args.ticker)
    if df is not None and not df.empty and "close" in df.columns and len(df) >= 15:
        prices = df["close"].values
        receipt = evaluate_avellaneda_stoikov_from_prices(
            prices=prices,
            inventory=args.inventory,
            risk_aversion=args.gamma,
            kappa=args.kappa,
            ticker=args.ticker,
        )
    else:
        receipt = calculate_avellaneda_stoikov(
            mid_price=args.price,
            inventory=args.inventory,
            volatility=args.volatility,
            risk_aversion=args.gamma,
            kappa=args.kappa,
            ticker=args.ticker,
            derivation_mode="PARAMETRIC_SYNTHETIC",
        )

    persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print(
        f"\n🎯 Avellaneda & Stoikov (2008) Optimal Market Making [{receipt.ticker}]"
        f"\n  Mid-Price=${receipt.mid_price:.2f} | Reservation Price r=${receipt.reservation_price:.2f} (Inventory Skew={receipt.inventory_skew_dollar:+.3f})"
        f"\n  Optimal Limit Quotes: Bid=${receipt.optimal_bid_price:.2f} (Fill Prob={receipt.bid_fill_probability*100:.1f}%) | Ask=${receipt.optimal_ask_price:.2f} (Fill Prob={receipt.ask_fill_probability*100:.1f}%)"
        f"\n  Optimal Spread=${receipt.optimal_spread_dollar:.3f} ({receipt.optimal_spread_bps:.1f} bps) | Current Inventory q={receipt.inventory_q}"
        f"\n  Parameters: Volatility σ={receipt.volatility_sigma*100:.2f}% | Risk Aversion γ={receipt.risk_aversion_gamma:.2f} | Book Liquidity κ={receipt.order_intensity_kappa:.2f}"
        f"\n  Inventory Risk Penalty=${receipt.inventory_risk_penalty:.4f} | Regime={receipt.regime}"
        f"\n  HMAC={receipt.hmac_signature[:16]}..."
    )


def cont_stoikov_lob_command(args: argparse.Namespace) -> None:
    """Run Rama Cont, Sasha Stoikov & Rishi Talreja (2010) Markovian LOB Queue Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.cont_stoikov_lob_queue import (
        calculate_cont_stoikov_lob,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    bid = float(getattr(args, "bid", 500.0))
    ask = float(getattr(args, "ask", 500.05))
    bid_depth = float(getattr(args, "bid_depth", 250.0))
    ask_depth = float(getattr(args, "ask_depth", 150.0))
    lambda_limit = float(getattr(args, "lambda_limit", 5.0))
    mu_market = float(getattr(args, "mu_market", 6.0))
    theta_cancel = float(getattr(args, "theta_cancel", 3.0))
    order_priority_k = int(getattr(args, "priority_k", 10))

    receipt = calculate_cont_stoikov_lob(
        best_bid=bid,
        best_ask=ask,
        bid_depth=bid_depth,
        ask_depth=ask_depth,
        lambda_limit=lambda_limit,
        mu_market=mu_market,
        theta_cancel=theta_cancel,
        order_priority_k=order_priority_k,
        ticker=ticker,
    )

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Cont, Stoikov & Talreja (2010) Markovian LOB Queue Dynamics")
    print("=" * 72)
    print(f"Ticker:               {receipt.ticker}")
    print(f"Best Quotes:          Bid ${receipt.best_bid:.4f} | Ask ${receipt.best_ask:.4f} | Mid ${receipt.mid_price:.4f}")
    print(f"Queue Depths:         Bid {receipt.bid_depth:.1f} shares | Ask {receipt.ask_depth:.1f} shares")
    print(f"Order Imbalance (OIR):{receipt.order_imbalance_ratio:+.4f}")
    print(f"P(Up-Tick | x, y):    {receipt.prob_up_tick*100:.2f}%")
    print(f"P(Down-Tick | x, y):  {receipt.prob_down_tick*100:.2f}%")
    print(f"E[Time to Move]:      {receipt.expected_duration_sec:.3f} s")
    print(f"Priority-{receipt.order_priority_k} Fill P:    Bid {receipt.bid_fill_prob*100:.2f}% | Ask {receipt.ask_fill_prob*100:.2f}%")
    print(f"Regime:               {receipt.regime}")
    print(f"Derivation Mode:      {receipt.derivation_mode}")
    print(f"HMAC-SHA256:          {receipt.hmac_signature[:16]}...")
    print("=" * 72)


def bhs_order_flow_command(args: argparse.Namespace) -> None:
    """Run Bruno Biais, Pierre Hillion & Chester Spatt (1995) LOB Order Flow Engine."""
    import json
    from dataclasses import asdict
    from src.analytics.biais_hillion_spatt_lob import (
        calculate_bhs_transition_matrix,
        evaluate_bhs_from_event_stream,
        persist_as_record,
    )

    ticker = (getattr(args, "ticker", None) or "SPY").strip().upper()
    events_raw = getattr(args, "events", None)
    if events_raw:
        ev_list = [x.strip() for x in events_raw.split(",") if x.strip()]
        receipt = calculate_bhs_transition_matrix(ev_list, ticker=ticker)
    else:
        receipt = evaluate_bhs_from_event_stream(ticker=ticker)

    if getattr(args, "persist", False):
        persist_as_record(receipt)

    if getattr(args, "json", False):
        print(json.dumps(asdict(receipt), indent=2))
        return

    print("=" * 72)
    print("Biais, Hillion & Spatt (1995) LOB Order Flow Transition Dynamics")
    print("=" * 72)
    print(f"Ticker:                    {receipt.ticker}")
    print(f"Sample Events:             {receipt.sample_events}")
    print(f"Diagonal Persistence (DPR):{receipt.diagonal_persistence_ratio:.4f}x")
    print(f"Liquidity Replenishment:   {receipt.liquidity_replenishment_ratio:.4f}")
    print(f"Order Flow Entropy:        {receipt.shannon_entropy_bits:.4f} bits")
    print(f"Clustering Intensity:      {receipt.clustering_intensity*100:.2f}%")
    print(f"Regime:                    {receipt.regime}")
    print(f"Derivation Mode:           {receipt.derivation_mode}")
    print(f"HMAC-SHA256:               {receipt.hmac_signature[:16]}...")
    print("=" * 72)
