"""Pástor & Stambaugh (2003) Systematic Liquidity Risk Factor & Liquidity Beta Engine.

Implements the market-wide systematic liquidity risk factor, order flow reversal price impact
parameter (gamma), autoregressive innovation filtering, and two-factor Liquidity Beta (beta_L).
Quantifies the systematic liquidity premium (7.5% per annum spread) and flight-to-safety resilience.

References:
    Pástor, L., & Stambaugh, R. F. (2003). Liquidity risk and expected stock returns.
    Journal of Political Economy, 111(3), 642-685.
    Campbell, J. Y., Grossman, S. J., & Wang, J. (1993). Trading volume and serial
    correlation in stock returns. The Quarterly Journal of Economics, 108(4), 905-939.
    Acharya, V. V., & Pedersen, L. H. (2005). Asset pricing with liquidity risk.
    Journal of Financial Economics, 77(2), 375-410.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hmac
import math
import numbers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

import src.data.db as db
from src.security.validators import assert_finite_number, validate_ticker
from src.security.audit import compute_receipt_hmac



@dataclass
class PastorStambaughReceipt:
    """Cryptographic audit receipt for Pástor-Stambaugh Systematic Liquidity Risk."""

    ticker: str
    benchmark_ticker: str
    sample_sessions: int
    lookback_window: int
    market_beta: float
    liquidity_beta: float  # beta_L (Sensitivity to systematic liquidity shocks)
    liquidity_beta_t_stat: float
    liquidity_beta_p_value: float
    is_liquidity_beta_significant: bool  # p < 0.05
    annualized_alpha_pct: float
    average_price_impact_gamma: float  # Order flow reversal coefficient gamma * 10^6
    liquidity_risk_regime: str  # HIGH_LIQUIDITY_BETA_PREMIUM, NEUTRAL, LIQUIDITY_HEDGE_DEFENSIVE
    expected_liquidity_premium_pct: float  # Annualized premium (e.g. beta_L * 7.5%)
    r_squared: float
    summary: str
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.signature:
            self.signature = self._compute_signature()

    def _compute_signature(self) -> str:
        """Compute deterministic HMAC-SHA256 signature across liquidity risk metrics."""
        payload = (
            f"{self.ticker}:{self.benchmark_ticker}:{self.sample_sessions}:{self.lookback_window}:"
            f"{self.market_beta:.4f}:{self.liquidity_beta:.4f}:{self.liquidity_beta_t_stat:.4f}:"
            f"{self.annualized_alpha_pct:.4f}:{self.average_price_impact_gamma:.4f}:"
            f"{self.expected_liquidity_premium_pct:.4f}:{self.liquidity_risk_regime}"
        )
        return compute_receipt_hmac("pastor_stambaugh", payload)

    def verify_integrity(self) -> bool:
        """Verify authenticity of the Pástor-Stambaugh liquidity receipt."""
        expected = self._compute_signature()
        return hmac.compare_digest(self.signature, expected)

    def to_dict(self) -> Dict[str, Any]:
        """Convert receipt to dictionary representation."""
        return asdict(self)


def _validate_real(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number, got bool")
    return assert_finite_number(value, name)


def _validate_int(value: Any, name: str, min_value: int = 1) -> int:
    _validate_real(value, name)
    if not isinstance(value, numbers.Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be at least {min_value}, got {int_val}")
    return int_val


def _align_clean_price_volume(
    prices: Union[pd.Series, np.ndarray, List[float]],
    volumes: Union[pd.Series, np.ndarray, List[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    s_p = prices.copy() if isinstance(prices, pd.Series) else pd.Series(prices)
    s_v = volumes.copy() if isinstance(volumes, pd.Series) else pd.Series(volumes)
    if isinstance(s_p.index, pd.DatetimeIndex) and not s_p.index.is_monotonic_increasing:
        s_p = s_p.sort_index()
    if isinstance(s_v.index, pd.DatetimeIndex) and not s_v.index.is_monotonic_increasing:
        s_v = s_v.sort_index()
    p_raw = pd.to_numeric(s_p, errors="coerce").to_numpy(dtype=float)
    v_raw = pd.to_numeric(s_v, errors="coerce").to_numpy(dtype=float)
    min_len = min(len(p_raw), len(v_raw))
    p_raw = p_raw[-min_len:]
    v_raw = v_raw[-min_len:]
    valid = np.isfinite(p_raw) & (p_raw > 0.0) & np.isfinite(v_raw) & (v_raw >= 0.0)
    return p_raw[valid], v_raw[valid]


def compute_stock_liquidity_gamma(
    returns: np.ndarray,
    market_returns: np.ndarray,
    volumes: np.ndarray,
    prices: np.ndarray,
) -> float:
    """Estimate Campbell-Grossman-Wang / Pástor-Stambaugh order flow reversal gamma.

    Model:
        r_{i,t+1}^e = theta_i + phi_i * r_{i,t} + gamma_i * sign(r_{i,t}^e) * v_{i,t} + eps_{i,t+1}

    where:
        r_{i,t}^e = r_{i,t} - r_{m,t} is excess return over market benchmark.
        v_{i,t} is normalized dollar volume (in millions).
        gamma_i < 0 reflects order-flow price impact reversal (illiquidity).

    Args:
        returns: Daily asset returns (T,).
        market_returns: Daily market returns (T,).
        volumes: Daily share trading volume (T,).
        prices: Daily stock close prices (T,).

    Returns:
        Estimated price impact parameter gamma (scaled by 10^6 for readability).
    """
    r_arr = np.asarray(returns, dtype=float)
    rm_arr = np.asarray(market_returns, dtype=float)
    v_arr = np.asarray(volumes, dtype=float)
    p_arr = np.asarray(prices, dtype=float)
    if not (len(r_arr) == len(rm_arr) == len(v_arr) == len(p_arr)):
        raise ValueError("returns, market_returns, volumes, and prices must have identical lengths")

    valid = (
        np.isfinite(r_arr)
        & np.isfinite(rm_arr)
        & np.isfinite(v_arr)
        & (v_arr >= 0.0)
        & np.isfinite(p_arr)
        & (p_arr > 0.0)
    )
    returns = r_arr[valid]
    market_returns = rm_arr[valid]
    volumes = v_arr[valid]
    prices = p_arr[valid]

    n = len(returns)
    if n < 10:
        return 0.0

    r_excess = returns - market_returns
    # Dollar volume in millions: (price * volume) / 1e6
    dollar_vol = (prices * volumes) / 1e6
    mean_vol = max(1e-4, float(np.mean(dollar_vol)))
    # Normalized dollar volume
    v_norm = dollar_vol / mean_vol

    # Predictors at time t: [Intercept, r_{i,t}, sign(r_{i,t}^e) * v_{i,t}]
    signed_flow = np.sign(r_excess[:-1]) * v_norm[:-1]
    y = r_excess[1:]  # r_{i,t+1}^e
    x_ret = returns[:-1]
    x_const = np.ones(n - 1)

    X = np.column_stack([x_const, x_ret, signed_flow])

    try:
        beta = np.linalg.pinv(X) @ y
        gamma = float(beta[2])
    except Exception:
        gamma = 0.0

    return gamma


def extract_liquidity_innovations(
    liquidity_series: np.ndarray,
) -> np.ndarray:
    """Extract unexpected market liquidity innovations via AR(2) filtering.

    Model:
        L_t = c_0 + c_1 * L_{t-1} + c_2 * L_{t-2} + u_t
    where u_t is the unforecasted liquidity innovation shock.

    Args:
        liquidity_series: 1D array of rolling liquidity measures L_t.

    Returns:
        Standardized innovation series u_t^* (mean 0, unit variance).
    """
    L = np.asarray(liquidity_series, dtype=float)
    L = L[np.isfinite(L)]
    n = len(L)
    if n == 0:
        raise ValueError("liquidity_series must contain at least one finite observation")
    if n < 12:
        # Fallback to simple differencing
        diff = np.diff(L, prepend=L[0])
        std_d = max(1e-6, float(np.std(diff, ddof=1))) if n > 1 else 1.0
        return diff / std_d

    # AR(2) model on L
    y = L[2:]
    X = np.column_stack([np.ones(n - 2), L[1:-1], L[:-2]])

    try:
        coef = np.linalg.pinv(X) @ y
        y_pred = X @ coef
        u = y - y_pred
        # Prepend two zeros for shape alignment
        innovations = np.concatenate([[0.0, 0.0], u])
    except Exception:
        innovations = np.diff(L, prepend=L[0])

    std_u = max(1e-6, float(np.std(innovations[2:], ddof=1))) if n > 3 else 1.0
    return innovations / std_u


def compute_liquidity_beta(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    liquidity_innovations: np.ndarray,
    risk_free_rate_ann: float = 0.04,
) -> Tuple[float, float, float, float, bool, float, float]:
    """Execute two-factor OLS regression to estimate Liquidity Beta (beta_L).

    Model:
        r_{i,t} - r_f = alpha + beta_M * (r_{m,t} - r_f) + beta_L * u_t^* + eps_t

    Args:
        asset_returns: Daily asset return series.
        market_returns: Daily market benchmark return series.
        liquidity_innovations: Standardized liquidity innovation series u_t^*.
        risk_free_rate_ann: Annual risk-free rate (default: 4.0%).

    Returns:
        Tuple of:
            (alpha_ann_pct, beta_M, beta_L, t_stat_beta_L, is_sig, p_val_beta_L, r_squared).
    """
    rf_ann = _validate_real(risk_free_rate_ann, "risk_free_rate_ann")
    ra = np.asarray(asset_returns, dtype=float)
    rm = np.asarray(market_returns, dtype=float)
    u = np.asarray(liquidity_innovations, dtype=float)
    if not (len(ra) == len(rm) == len(u)):
        raise ValueError("asset_returns, market_returns, and liquidity_innovations must have identical lengths")

    valid = np.isfinite(ra) & np.isfinite(rm) & np.isfinite(u)
    ra = ra[valid]
    rm = rm[valid]
    u = u[valid]
    n = len(ra)
    if n < 4:
        raise ValueError(f"Insufficient finite observations ({n}) for liquidity beta regression; need at least 4")

    rf_daily = rf_ann / 252.0
    y = ra - rf_daily
    mkt_excess = rm - rf_daily
    u_norm = u

    X = np.column_stack([np.ones(n), mkt_excess, u_norm])
    k_params = 3
    dof = max(1, n - k_params)

    # OLS estimation
    beta_hat = np.linalg.pinv(X) @ y
    alpha_daily = float(beta_hat[0])
    beta_M = float(beta_hat[1])
    beta_L = float(beta_hat[2])

    # White HC0 robust covariance matrix
    residuals = y - (X @ beta_hat)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum(residuals**2))
    r_sq = float(max(0.0, 1.0 - (ss_res / max(1e-12, ss_tot))))

    XtX_inv = np.linalg.pinv(X.T @ X)
    S = np.zeros((k_params, k_params))
    for t in range(n):
        x_t = X[t : t + 1]
        S += (residuals[t] ** 2) * (x_t.T @ x_t)
    hc0_cov = XtX_inv @ S @ XtX_inv

    se_beta_L = math.sqrt(max(1e-12, float(hc0_cov[2, 2])))
    t_stat_beta_L = float(beta_L / se_beta_L)

    # Two-sided Gaussian p-value approximation
    z = abs(t_stat_beta_L)
    p_val_beta_L = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))
    is_sig = p_val_beta_L < 0.05

    alpha_ann_pct = float(alpha_daily * 252.0 * 100.0)

    return alpha_ann_pct, beta_M, beta_L, t_stat_beta_L, is_sig, p_val_beta_L, r_sq


def classify_pastor_stambaugh_regime(
    liquidity_beta: float,
) -> Tuple[str, float]:
    """Classify systematic liquidity risk exposure regime and expected premium.

    Based on Pástor & Stambaugh (2003)'s empirical 7.5% annualized liquidity decile spread.

    Args:
        liquidity_beta: Asset's sensitivity to market liquidity shocks (beta_L).

    Returns:
        Tuple of (liquidity_risk_regime, expected_liquidity_premium_pct).
    """
    beta_val = _validate_real(liquidity_beta, "liquidity_beta")
    expected_premium = float(round(beta_val * 7.50, 2))

    if beta_val > 0.50:
        regime = "HIGH_LIQUIDITY_BETA_PREMIUM"
    elif beta_val < -0.20:
        regime = "LIQUIDITY_HEDGE_DEFENSIVE"
    else:
        regime = "NEUTRAL_LIQUIDITY_PROFILE"

    return regime, expected_premium


def evaluate_pastor_stambaugh_profile(
    ticker: str,
    asset_prices: Union[pd.Series, np.ndarray, List[float]],
    asset_volumes: Union[pd.Series, np.ndarray, List[float]],
    benchmark_ticker: str = "SPY",
    benchmark_prices: Optional[Union[pd.Series, np.ndarray, List[float]]] = None,
    benchmark_volumes: Optional[Union[pd.Series, np.ndarray, List[float]]] = None,
    lookback_window: int = 60,
    risk_free_rate_ann: float = 0.04,
    db_path: Optional[Path] = None,
) -> PastorStambaughReceipt:
    """Evaluate complete Pástor-Stambaugh Systematic Liquidity Risk & Beta Profile.

    Args:
        ticker: Asset ticker symbol.
        asset_prices: Daily closing prices.
        asset_volumes: Daily share trading volume.
        benchmark_ticker: Benchmark ticker symbol (default: 'SPY').
        benchmark_prices: Optional benchmark prices series.
        benchmark_volumes: Optional benchmark volumes series.
        lookback_window: Rolling observation window in sessions (default: 60).
        risk_free_rate_ann: Annual risk-free rate (default: 4.0%).
        db_path: Optional SQLite database path.

    Returns:
        PastorStambaughReceipt with HMAC-SHA256 signature and tamper detection.
    """
    clean_ticker = validate_ticker(ticker)
    clean_bench = validate_ticker(benchmark_ticker)
    lookback_int = _validate_int(lookback_window, "lookback_window", min_value=15)
    rf_ann = _validate_real(risk_free_rate_ann, "risk_free_rate_ann")

    p_asset_clean, v_asset_clean = _align_clean_price_volume(asset_prices, asset_volumes)
    min_len = len(p_asset_clean)
    if min_len < 20:
        raise ValueError(f"Insufficient asset price/volume history ({min_len}), need at least 20 sessions")

    # Load benchmark data if not provided
    if benchmark_prices is None or benchmark_volumes is None:
        df_bench = db.get_observations(clean_bench, db_path=db_path)
        if df_bench.empty or len(df_bench) < 20:
            raise ValueError(f"Insufficient benchmark observations for {clean_bench}. Synchronize {clean_bench} first.")
        if "session_date" in df_bench.columns:
            df_bench = df_bench.sort_values("session_date").drop_duplicates(subset=["session_date"])
        p_col = "adj_close" if "adj_close" in df_bench.columns else "close"
        p_mkt_clean, v_mkt_clean = _align_clean_price_volume(df_bench[p_col], df_bench["volume"])
    else:
        p_mkt_clean, v_mkt_clean = _align_clean_price_volume(benchmark_prices, benchmark_volumes)

    aligned_len = min(len(p_asset_clean), len(p_mkt_clean))
    if aligned_len < 20:
        raise ValueError(f"Insufficient aligned observations ({aligned_len}) between {clean_ticker} and {clean_bench}")

    # Align series
    p_asset = p_asset_clean[-aligned_len:]
    v_asset = v_asset_clean[-aligned_len:]
    p_mkt = p_mkt_clean[-aligned_len:]
    v_mkt = v_mkt_clean[-aligned_len:]

    r_asset = np.diff(p_asset) / p_asset[:-1]
    r_mkt = np.diff(p_mkt) / p_mkt[:-1]
    v_asset_sl = v_asset[1:]
    p_asset_sl = p_asset[1:]
    v_mkt_sl = v_mkt[1:]
    p_mkt_sl = p_mkt[1:]

    total_sessions = len(r_asset)
    window = min(lookback_int, total_sessions)

    # Slice lookback window
    r_a_win = r_asset[-window:]
    r_m_win = r_mkt[-window:]
    v_a_win = v_asset_sl[-window:]
    p_a_win = p_asset_sl[-window:]
    v_m_win = v_mkt_sl[-window:]
    p_m_win = p_mkt_sl[-window:]

    # 1. Compute stock-level order flow reversal gamma
    gamma_stock = compute_stock_liquidity_gamma(
        returns=r_a_win,
        market_returns=r_m_win,
        volumes=v_a_win,
        prices=p_a_win,
    )

    # 2. Compute rolling market liquidity series (Amihud order flow proxy)
    # Market dollar volume in millions
    mkt_dollar_vol = (p_m_win * v_m_win) / 1e6
    safe_mkt_dvol = np.maximum(1e-4, mkt_dollar_vol)
    # Daily market price impact measure L_t = - |r_m| / DollarVol (scaled)
    # Negative because high price movement per dollar traded = low liquidity
    mkt_liquidity = -(np.abs(r_m_win) / safe_mkt_dvol) * 1e3

    # 3. Extract market liquidity innovations via AR(2) filtering
    u_innovations = extract_liquidity_innovations(mkt_liquidity)

    # 4. Compute Liquidity Beta (beta_L)
    alpha_ann, beta_M, beta_L, t_stat, is_sig, p_val, r_sq = compute_liquidity_beta(
        asset_returns=r_a_win,
        market_returns=r_m_win,
        liquidity_innovations=u_innovations,
        risk_free_rate_ann=rf_ann,
    )

    # 5. Classify regime & expected liquidity premium
    regime, expected_prem = classify_pastor_stambaugh_regime(beta_L)

    sig_label = "YES (p < 0.05)" if is_sig else "NO (p >= 0.05)"
    summary = (
        f"Pástor-Stambaugh Liquidity Risk Profile for {clean_ticker} vs {clean_bench} ({window} sessions): "
        f"Liquidity Beta (β_L): {beta_L:+.3f} (t={t_stat:+.2f}, Sig: {sig_label}), "
        f"Market Beta (β_M): {beta_M:.2f}, Alpha: {alpha_ann:+.2f}% Ann. "
        f"Order Flow Gamma: {gamma_stock:+.4f}. "
        f"Regime: {regime} (Expected Liquidity Premium: {expected_prem:+.2f}%/yr)."
    )

    receipt = PastorStambaughReceipt(
        ticker=clean_ticker,
        benchmark_ticker=clean_bench,
        sample_sessions=total_sessions,
        lookback_window=window,
        market_beta=beta_M,
        liquidity_beta=beta_L,
        liquidity_beta_t_stat=t_stat,
        liquidity_beta_p_value=p_val,
        is_liquidity_beta_significant=is_sig,
        annualized_alpha_pct=alpha_ann,
        average_price_impact_gamma=gamma_stock,
        liquidity_risk_regime=regime,
        expected_liquidity_premium_pct=expected_prem,
        r_squared=r_sq,
        summary=summary,
    )

    return receipt
