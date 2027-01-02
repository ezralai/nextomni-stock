"""Track 123: Hardening src/analytics/backtester.py & src/analytics/eda.py."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.backtester import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    run_forecast_backtest,
)
from src.analytics.eda import compute_stock_analytics, generate_eda_figures


def _sample_ohlcv(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n)))
    return pd.DataFrame(
        {
            "session_date": dates.strftime("%Y-%m-%d"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(100_000, 500_000, size=n),
        }
    )


class TestBacktesterHardening:
    """Verify non-bool Integral/Real guards and missing-column guard in backtester."""

    def test_sharpe_and_sortino_reject_bool_and_non_finite_params(self) -> None:
        rets = [0.01, -0.005, 0.02, 0.003]
        with pytest.raises(ValueError, match="periods_per_year"):
            calculate_sharpe_ratio(rets, periods_per_year=True)
        with pytest.raises(ValueError, match="periods_per_year"):
            calculate_sharpe_ratio(rets, periods_per_year=252.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="risk_free_rate"):
            calculate_sharpe_ratio(rets, risk_free_rate=float("nan"))
        with pytest.raises(ValueError, match="risk_free_rate"):
            calculate_sharpe_ratio(rets, risk_free_rate=True)

        with pytest.raises(ValueError, match="periods_per_year"):
            calculate_sortino_ratio(rets, periods_per_year=True)
        with pytest.raises(ValueError, match="target_return"):
            calculate_sortino_ratio(rets, target_return=float("inf"))
        with pytest.raises(ValueError, match="target_return"):
            calculate_sortino_ratio(rets, target_return=False)

    def test_run_forecast_backtest_rejects_bool_float_and_missing_session_date(self) -> None:
        df = _sample_ohlcv()
        with pytest.raises(ValueError, match="horizon_sessions"):
            run_forecast_backtest(df, horizon_sessions=True, min_train_sessions=30, model_family="linear")
        with pytest.raises(ValueError, match="horizon_sessions"):
            run_forecast_backtest(df, horizon_sessions=1.5, min_train_sessions=30, model_family="linear")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="min_train_sessions"):
            run_forecast_backtest(df, horizon_sessions=1, min_train_sessions=True, model_family="linear")
        with pytest.raises(ValueError, match="fee_bps"):
            run_forecast_backtest(df, fee_bps=True, min_train_sessions=30, model_family="linear")
        with pytest.raises(ValueError, match="threshold_return_bps"):
            run_forecast_backtest(df, threshold_return_bps=False, min_train_sessions=30, model_family="linear")
        with pytest.raises(ValueError, match="target_annual_vol"):
            run_forecast_backtest(df, target_annual_vol=True, min_train_sessions=30, model_family="linear")
        with pytest.raises(ValueError, match="max_leverage"):
            run_forecast_backtest(df, max_leverage=True, min_train_sessions=30, model_family="linear")
        with pytest.raises(ValueError, match="session_date"):
            run_forecast_backtest(df.drop(columns=["session_date"]), min_train_sessions=30, model_family="linear")


class TestEdaHardening:
    """Verify positive-price neutralization and volume-optional figure generation in EDA."""

    def test_compute_stock_analytics_neutralizes_non_positive_prices(self) -> None:
        df = pd.DataFrame(
            {
                "session_date": ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"],
                "adj_close": [0.0, -5.0, 100.0, 110.0],
            }
        )
        enhanced, stats = compute_stock_analytics(df)
        assert stats.first_price == 100.0
        assert stats.last_price == 110.0
        assert stats.min_price == 100.0
        assert stats.cumulative_return_pct == 10.0

        # generate_eda_figures works cleanly even when optional volume column is absent
        figs = generate_eda_figures(enhanced, "AAPL")
        assert set(figs.keys()) == {
            "price_and_volume",
            "return_distribution",
            "rolling_volatility",
            "drawdown",
        }
