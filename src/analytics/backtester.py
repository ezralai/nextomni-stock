"""Quantitative backtesting and execution simulation engine for NextOmni Stock.

Simulates walk-forward quantitative trading strategies driven by multi-horizon forecast models,
accounting for transaction friction (brokerage commission & slippage), and evaluating
risk-adjusted performance (Annualized Sharpe, Sortino ratio, Drawdown, Profit Factor).
"""

from dataclasses import dataclass
import numbers
from typing import List, Optional, Union
import numpy as np
import pandas as pd

from src.config import PRICE_COLUMN
from src.features.builder import build_feature_matrix
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.base_model import BaseForecaster
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.stacking import StackingForecaster
from src.security.validators import validate_model_family


@dataclass
class BacktestMetrics:
    """Summary risk-adjusted metrics for strategy evaluation."""
    total_return_pct: float
    benchmark_return_pct: float
    annualized_return_pct: float
    annualized_sharpe: float
    annualized_sortino: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    total_trades: int
    fee_drag_pct: float
    avg_exposure: float = 1.0


@dataclass
class BacktestResult:
    """Complete backtest output including equity curve time series and metrics."""
    metrics: BacktestMetrics
    equity_df: pd.DataFrame


def calculate_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series, List[float]],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualized Sharpe Ratio.

    Args:
        returns: Daily or periodic strategy returns.
        risk_free_rate: Annualized risk-free benchmark rate.
        periods_per_year: Number of trading sessions per year (252 for stocks).

    Returns:
        Annualized Sharpe ratio (returns 0.0 if standard deviation is zero).
    """
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, numbers.Integral):
        raise ValueError(f"periods_per_year must be an integer >= 1, got {periods_per_year!r}.")
    periods_per_year = int(periods_per_year)
    if periods_per_year < 1:
        raise ValueError(f"periods_per_year must be >= 1, got {periods_per_year}.")
    if (
        isinstance(risk_free_rate, bool)
        or not isinstance(risk_free_rate, numbers.Real)
        or not np.isfinite(float(risk_free_rate))
    ):
        raise ValueError(f"risk_free_rate must be a finite real number, got {risk_free_rate!r}.")
    risk_free_rate = float(risk_free_rate)
    arr = np.asarray(returns, dtype=float)
    clean = arr[np.isfinite(arr)]
    if len(clean) < 2:
        return 0.0

    rf_per_period = risk_free_rate / periods_per_year
    excess = clean - rf_per_period
    std = float(np.std(excess, ddof=1))
    if std <= 1e-8:
        return 0.0

    mean_excess = float(np.mean(excess))
    return float((mean_excess / std) * np.sqrt(periods_per_year))


def calculate_sortino_ratio(
    returns: Union[np.ndarray, pd.Series, List[float]],
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualized Sortino Ratio focusing on downside volatility.

    Args:
        returns: Daily or periodic strategy returns.
        target_return: Minimum acceptable return (default: 0.0).
        periods_per_year: Number of trading sessions per year.

    Returns:
        Annualized Sortino ratio (returns 0.0 if downside deviation is zero).
    """
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, numbers.Integral):
        raise ValueError(f"periods_per_year must be an integer >= 1, got {periods_per_year!r}.")
    periods_per_year = int(periods_per_year)
    if periods_per_year < 1:
        raise ValueError(f"periods_per_year must be >= 1, got {periods_per_year}.")
    if (
        isinstance(target_return, bool)
        or not isinstance(target_return, numbers.Real)
        or not np.isfinite(float(target_return))
    ):
        raise ValueError(f"target_return must be a finite real number, got {target_return!r}.")
    target_return = float(target_return)
    arr = np.asarray(returns, dtype=float)
    clean = arr[np.isfinite(arr)]
    if len(clean) < 2:
        return 0.0

    target_per_period = target_return / periods_per_year
    excess = clean - target_per_period
    downside_diff = np.minimum(excess, 0.0)
    downside_variance = np.mean(downside_diff ** 2)
    downside_dev = np.sqrt(downside_variance)

    if downside_dev <= 1e-8:
        return 0.0

    mean_excess = float(np.mean(excess))
    return float((mean_excess / downside_dev) * np.sqrt(periods_per_year))


def calculate_max_drawdown(equity: Union[np.ndarray, pd.Series, List[float]]) -> float:
    """Calculate maximum peak-to-trough percentage decline.

    Returns:
        Max drawdown as positive percentage (e.g. 15.5 for 15.5% drawdown).
    """
    eq = np.asarray(equity, dtype=float)
    eq = eq[np.isfinite(eq)]
    if len(eq) < 2:
        return 0.0

    running_max = np.maximum.accumulate(eq)
    drawdowns = (running_max - eq) / np.maximum(running_max, 1e-8)
    return float(np.max(drawdowns) * 100.0)


def _clone_forecaster(forecaster: BaseForecaster, purge_gap: int) -> BaseForecaster:
    """Create a fresh unfitted clone preserving configured hyperparameters and purge_gap."""
    if isinstance(forecaster, LinearRegressionForecaster):
        return LinearRegressionForecaster(
            alpha=forecaster.alpha,
            model_version=forecaster.model_version,
        )
    if isinstance(forecaster, GradientBoostingForecaster):
        return GradientBoostingForecaster(
            max_depth=forecaster.max_depth,
            min_samples_leaf=forecaster.min_samples_leaf,
            l2_regularization=forecaster.l2_regularization,
            max_iter=forecaster.max_iter,
            random_state=forecaster.random_state,
            model_version=forecaster.model_version,
        )
    if isinstance(forecaster, StackingForecaster):
        return StackingForecaster(
            linear_forecaster=_clone_forecaster(forecaster.linear_model, purge_gap),
            gb_forecaster=_clone_forecaster(forecaster.gb_model, purge_gap),
            n_splits=forecaster.n_splits,
            min_fold_size=forecaster.min_fold_size,
            purge_gap=max(purge_gap, getattr(forecaster, "purge_gap", 0)),
            model_version=forecaster.model_version,
        )
    if isinstance(forecaster, ConvexEnsembleForecaster):
        return ConvexEnsembleForecaster(
            linear_forecaster=_clone_forecaster(forecaster.linear_model, purge_gap),
            gb_forecaster=_clone_forecaster(forecaster.gb_model, purge_gap),
            n_splits=forecaster.n_splits,
            purge_gap=max(purge_gap, getattr(forecaster, "purge_gap", 0)),
            model_version=forecaster.model_version,
        )
    if isinstance(forecaster, RegimeAdaptiveForecaster):
        return RegimeAdaptiveForecaster(
            linear_forecaster=_clone_forecaster(forecaster.linear_model, purge_gap),
            gb_forecaster=_clone_forecaster(forecaster.gb_model, purge_gap),
            regime_weights=forecaster.regime_weights,
            model_version=forecaster.model_version,
        )
    return forecaster.__class__()


def run_forecast_backtest(
    df: pd.DataFrame,
    forecaster: Optional[BaseForecaster] = None,
    horizon_sessions: int = 1,
    fee_bps: float = 5.0,
    min_train_sessions: int = 120,
    model_family: str = "ensemble",
    threshold_return_bps: float = 0.0,
    sizing_mode: str = "fixed",
    target_annual_vol: float = 0.15,
    max_leverage: float = 1.0,
) -> BacktestResult:
    """Execute an expanding-window walk-forward out-of-sample backtest.

    Strategy Logic:
    - At session t, train model on features P_{<= t}.
    - Forecast expected return r_hat_{t+k}.
    - Determine position size:
      * 'fixed': 1.0 if r_hat > threshold else 0.0.
      * 'vol_target': Scale exposure inversely with historical volatility to target annual volatility.
      * 'half_kelly': Scale exposure proportional to expected return / variance.
    - Deduct transaction costs (fee_bps) on turnover.
    - Track net daily portfolio returns and compounding equity curves.

    Args:
        df: Chronologically sorted observations DataFrame.
        forecaster: Optional pre-configured BaseForecaster.
        horizon_sessions: Step horizon (1, 5, or 21 sessions).
        fee_bps: One-way transaction fee in basis points (5 bps = 0.05%).
        min_train_sessions: Initial burn-in training sessions.
        model_family: Model family if forecaster not provided ("ensemble", "linear", "gradient_boosting").
        threshold_return_bps: Minimum forecasted return to enter long position in bps.
        sizing_mode: Position sizing mechanism ('fixed', 'vol_target', 'half_kelly').
        target_annual_vol: Desired annualized volatility when using 'vol_target' (e.g. 0.15 for 15%).
        max_leverage: Maximum allowed portfolio leverage (default: 1.0).

    Returns:
        BacktestResult with detailed time series and summary metrics.
    """
    valid_sizing = {"fixed", "vol_target", "half_kelly"}
    if sizing_mode not in valid_sizing:
        raise ValueError(f"Invalid sizing_mode '{sizing_mode}'. Must be one of {sorted(list(valid_sizing))}")
    if isinstance(horizon_sessions, bool) or not isinstance(horizon_sessions, numbers.Integral):
        raise ValueError(f"horizon_sessions must be an integer >= 1, got {horizon_sessions!r}")
    horizon_sessions = int(horizon_sessions)
    if horizon_sessions < 1:
        raise ValueError(f"horizon_sessions must be >= 1, got {horizon_sessions}")
    if isinstance(min_train_sessions, bool) or not isinstance(min_train_sessions, numbers.Integral):
        raise ValueError(f"min_train_sessions must be an integer >= 10, got {min_train_sessions!r}")
    min_train_sessions = int(min_train_sessions)
    if min_train_sessions < 10:
        raise ValueError(f"min_train_sessions must be >= 10, got {min_train_sessions}")
    if (
        isinstance(fee_bps, bool)
        or not isinstance(fee_bps, numbers.Real)
        or not np.isfinite(float(fee_bps))
        or float(fee_bps) < 0.0
    ):
        raise ValueError(f"fee_bps must be finite and >= 0, got {fee_bps!r}")
    if (
        isinstance(threshold_return_bps, bool)
        or not isinstance(threshold_return_bps, numbers.Real)
        or not np.isfinite(float(threshold_return_bps))
    ):
        raise ValueError(f"threshold_return_bps must be finite, got {threshold_return_bps!r}")
    if (
        isinstance(target_annual_vol, bool)
        or not isinstance(target_annual_vol, numbers.Real)
        or not np.isfinite(float(target_annual_vol))
        or float(target_annual_vol) <= 0.0
    ):
        raise ValueError(f"target_annual_vol must be finite and > 0, got {target_annual_vol!r}")
    if (
        isinstance(max_leverage, bool)
        or not isinstance(max_leverage, numbers.Real)
        or not np.isfinite(float(max_leverage))
        or float(max_leverage) <= 0.0
    ):
        raise ValueError(f"max_leverage must be finite and > 0, got {max_leverage!r}")
    fee_bps = float(fee_bps)
    threshold_return_bps = float(threshold_return_bps)
    target_annual_vol = float(target_annual_vol)
    max_leverage = float(max_leverage)
    if "session_date" not in df.columns:
        raise ValueError("DataFrame must contain 'session_date' column for walk-forward backtest.")
    valid_family = validate_model_family(model_family) if forecaster is None else model_family
    data = df.copy().sort_values("session_date", ascending=True).reset_index(drop=True)
    n_total = len(data)
    purge_gap = max(0, int(horizon_sessions) - 1)

    if n_total < min_train_sessions + horizon_sessions + 5:
        raise ValueError(
            f"Insufficient sessions ({n_total}) for walk-forward backtest "
            f"with min_train={min_train_sessions} and horizon={horizon_sessions}."
        )

    fee_rate = fee_bps / 10000.0
    threshold = threshold_return_bps / 10000.0

    # Build feature matrix
    feat_df, feat_cols = build_feature_matrix(
        data, include_target=True, horizon_sessions=horizon_sessions
    )
    valid_df = feat_df.dropna(subset=feat_cols).copy().reset_index(drop=True)
    n_valid = len(valid_df)
    first_eval_idx = min_train_sessions + purge_gap

    if n_valid - horizon_sessions <= first_eval_idx:
        raise ValueError(
            f"Insufficient sessions ({n_valid} feature-ready rows) for purged walk-forward backtest "
            f"with min_train={min_train_sessions}, purge_gap={purge_gap}, and horizon={horizon_sessions}."
        )

    dates: List[str] = []
    prices: List[float] = []
    pred_returns: List[float] = []
    signals: List[float] = []
    asset_returns: List[float] = []
    strat_returns: List[float] = []
    fee_costs: List[float] = []

    current_position = 0.0

    for t in range(first_eval_idx, n_valid - horizon_sessions):
        # 1. Purged training fold: row i has target at i + h <= t  <=>  i < t - purge_gap
        train_end = t - purge_gap
        train_fold = valid_df.iloc[:train_end].dropna(subset=["target_price"])
        X_tr = train_fold[feat_cols]
        y_tr = train_fold["target_price"]
        p_tr = train_fold[PRICE_COLUMN]

        # Initialize or clone model
        if forecaster is None:
            if valid_family == "linear":
                model: BaseForecaster = LinearRegressionForecaster(alpha=1.0)
            elif valid_family == "gradient_boosting":
                model = GradientBoostingForecaster(max_depth=2, max_iter=30, random_state=42)
            elif valid_family == "adaptive_ensemble":
                model = RegimeAdaptiveForecaster()
            elif valid_family == "stacking":
                model = StackingForecaster(purge_gap=purge_gap)
            else:
                model = ConvexEnsembleForecaster(purge_gap=purge_gap)
        else:
            # Re-instantiate identical model family preserving configured hyperparameters & purge_gap
            model = _clone_forecaster(forecaster, purge_gap=purge_gap)

        model.fit(X_tr, y_tr, p_tr, fit_quantiles=False)

        # 2. Predict on observation t
        eval_row = valid_df.iloc[t : t + 1]
        p_t = float(eval_row[PRICE_COLUMN].iloc[0])
        p_next = float(valid_df.iloc[t + horizon_sessions][PRICE_COLUMN])
        session_date = str(valid_df.iloc[t + horizon_sessions]["session_date"])

        pred_price = float(model.predict(eval_row[feat_cols], p_t)[0])
        pred_ret = (pred_price - p_t) / p_t
        realized_asset_ret = (p_next - p_t) / p_t

        # 3. Position decision based on sizing_mode
        if pred_ret > threshold:
            if sizing_mode == "vol_target":
                # Rolling 20-session historical volatility from training fold (strictly <= t)
                p_hist = p_tr.tail(21)
                if len(p_hist) >= 5:
                    pct_changes = p_hist.pct_change(fill_method=None).dropna()
                    hist_vol = float(pct_changes.std(ddof=1) * np.sqrt(252))
                else:
                    hist_vol = target_annual_vol

                safe_vol = max(hist_vol, 1e-4) if np.isfinite(hist_vol) and hist_vol > 0 else target_annual_vol
                raw_pos = target_annual_vol / safe_vol
                target_position = float(np.clip(raw_pos, 0.1, max_leverage))
            elif sizing_mode == "half_kelly":
                p_hist = p_tr.tail(21)
                if len(p_hist) >= 5:
                    pct_changes = p_hist.pct_change(fill_method=None).dropna()
                    var_daily = float(pct_changes.var(ddof=1))
                else:
                    var_daily = 0.0004
                safe_var = (
                    max(var_daily * max(horizon_sessions, 1), 1e-5)
                    if np.isfinite(var_daily) and var_daily > 0
                    else 0.0004
                )
                raw_pos = 0.5 * (pred_ret / safe_var)
                target_position = float(np.clip(raw_pos, 0.0, max_leverage))
            else:
                target_position = 1.0
        else:
            target_position = 0.0

        # Transaction cost on rebalancing into target_position at origin t
        turnover = abs(target_position - current_position)
        cost = turnover * fee_rate

        # Net strategy return over [t, t + horizon_sessions] holding target_position
        net_strat_ret = (target_position * realized_asset_ret) - cost

        dates.append(session_date)
        prices.append(p_next)
        pred_returns.append(pred_ret)
        signals.append(target_position)
        asset_returns.append(realized_asset_ret)
        strat_returns.append(net_strat_ret)
        fee_costs.append(cost)

        current_position = target_position

    # Construct compounding equity series (starting at 100.0)
    strat_equity = [100.0]
    bench_equity = [100.0]

    for s_ret, a_ret in zip(strat_returns, asset_returns):
        strat_equity.append(max(0.0, strat_equity[-1] * (1.0 + s_ret)))
        bench_equity.append(max(0.0, bench_equity[-1] * (1.0 + a_ret)))

    strat_eq_arr = np.array(strat_equity[1:])
    bench_eq_arr = np.array(bench_equity[1:])

    total_return_pct = float((strat_eq_arr[-1] - 100.0))
    benchmark_return_pct = float((bench_eq_arr[-1] - 100.0))

    n_periods = len(strat_returns)
    years = max(n_periods / (252.0 / horizon_sessions), 0.1)
    if strat_eq_arr[-1] > 0.0:
        ann_return_pct = float(((strat_eq_arr[-1] / 100.0) ** (1.0 / years) - 1.0) * 100.0)
    else:
        ann_return_pct = -100.0

    periods_yr = max(1, int(round(252.0 / horizon_sessions)))
    annualized_sharpe = calculate_sharpe_ratio(strat_returns, periods_per_year=periods_yr)
    annualized_sortino = calculate_sortino_ratio(strat_returns, periods_per_year=periods_yr)
    max_dd_pct = calculate_max_drawdown(strat_eq_arr)

    # Win rate and profit factor on active positions
    active_returns = [r for pos, r in zip(signals, strat_returns) if pos > 0]
    wins = [r for r in active_returns if r > 0]
    losses = [r for r in active_returns if r < 0]

    win_rate_pct = float((len(wins) / len(active_returns) * 100.0)) if active_returns else 0.0
    gross_gains = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = (
        float(gross_gains / gross_losses) if gross_losses > 1e-8 else (2.0 if gross_gains > 0 else 1.0)
    )

    trades_count = int(np.sum(np.abs(np.diff([0.0] + signals)) > 0))
    total_fee_drag = float(sum(fee_costs) * 100.0)
    avg_exposure = float(np.mean(signals)) if signals else 0.0

    metrics = BacktestMetrics(
        total_return_pct=round(total_return_pct, 2),
        benchmark_return_pct=round(benchmark_return_pct, 2),
        annualized_return_pct=round(ann_return_pct, 2),
        annualized_sharpe=round(annualized_sharpe, 3),
        annualized_sortino=round(annualized_sortino, 3),
        max_drawdown_pct=round(max_dd_pct, 2),
        win_rate_pct=round(win_rate_pct, 2),
        profit_factor=round(profit_factor, 2),
        total_trades=trades_count,
        fee_drag_pct=round(total_fee_drag, 2),
        avg_exposure=round(avg_exposure, 3),
    )

    equity_df = pd.DataFrame(
        {
            "session_date": dates,
            "settlement_price": prices,
            "forecast_return_pct": [r * 100.0 for r in pred_returns],
            "position": signals,
            "asset_return_pct": [r * 100.0 for r in asset_returns],
            "strategy_return_pct": [r * 100.0 for r in strat_returns],
            "strategy_equity": strat_eq_arr,
            "benchmark_equity": bench_eq_arr,
        }
    )

    return BacktestResult(metrics=metrics, equity_df=equity_df)
