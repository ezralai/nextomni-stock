"""Track 124: Hardening src/analytics/risk.py & src/analytics/portfolio.py."""

import numpy as np
import pandas as pd
import pytest

from src.analytics.portfolio import (
    build_aligned_returns_matrix,
    compute_cvar_and_marginal_contributions,
    compute_cvar_min_weights,
    compute_hrp_weights,
    compute_tail_risk_parity_weights,
    optimize_alpha_portfolio,
)
from src.analytics.risk import (
    calculate_var_gaussian,
    compute_multi_horizon_risk_profile,
    compute_path_risk_profile,
    simulate_macro_stress_scenarios,
)
from src.analytics.screener import ScreenerRecord


class TestRiskHardening:
    """Verify non-bool Integral/Real guards and path-risk non-positive/session_date guards."""

    def test_var_and_horizons_and_stress_reject_bool_and_invalid_types(self) -> None:
        rets = [0.01, -0.02, 0.005, -0.01, 0.015, -0.005]
        with pytest.raises(ValueError, match="confidence_level"):
            calculate_var_gaussian(rets, confidence_level=True)
        with pytest.raises(ValueError, match="confidence_level"):
            calculate_var_gaussian(rets, confidence_level="0.95")  # type: ignore[arg-type]

        df = pd.DataFrame(
            {
                "session_date": pd.bdate_range("2025-01-02", periods=30).strftime("%Y-%m-%d"),
                "adj_close": np.linspace(100.0, 115.0, 30),
            }
        )
        with pytest.raises(ValueError, match="Horizon"):
            compute_multi_horizon_risk_profile(df, horizons=[True])
        with pytest.raises(ValueError, match="Horizon"):
            compute_multi_horizon_risk_profile(df, horizons=[1.5])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="position_value"):
            simulate_macro_stress_scenarios(df, position_value=True)

    def test_compute_path_risk_profile_handles_missing_session_date_and_corrupt_prices(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=10)
        df = pd.DataFrame(
            {"adj_close": [100.0, 105.0, np.inf, 0.0, -5.0, 102.0, 98.0, 104.0, 103.0, 101.0]},
            index=dates,
        )
        receipt = compute_path_risk_profile(df, ticker="AAPL")
        assert receipt.sample_sessions == 7
        assert receipt.current_price == 101.0
        assert receipt.high_water_mark == 105.0
        assert np.isfinite(receipt.max_drawdown_pct)


class TestPortfolioHardening:
    """Verify non-bool Integral/Real bounds and CVaR alpha guards in portfolio.py."""

    def test_aligned_returns_and_hrp_and_cvar_guards(self) -> None:
        with pytest.raises(ValueError, match="min_sessions"):
            build_aligned_returns_matrix(["AAPL"], min_sessions=True)
        with pytest.raises(ValueError, match="min_sessions"):
            build_aligned_returns_matrix(["AAPL"], min_sessions=40.5)  # type: ignore[arg-type]

        cov = np.array([[0.04, 0.01], [0.01, 0.09]])
        with pytest.raises(ValueError, match="max_weight"):
            compute_hrp_weights(cov, max_weight=True)
        with pytest.raises(ValueError, match="max_weight"):
            compute_hrp_weights(cov, max_weight=1.5)

        rng = np.random.default_rng(124)
        rets = rng.normal(0.0005, 0.01, size=(40, 2))
        w = np.array([0.5, 0.5])
        with pytest.raises(ValueError, match="alpha"):
            compute_cvar_and_marginal_contributions(w, rets, alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            compute_cvar_min_weights(rets, alpha=1.0)
        with pytest.raises(ValueError, match="alpha"):
            compute_cvar_min_weights(rets, alpha=True)
        with pytest.raises(ValueError, match="alpha"):
            compute_tail_risk_parity_weights(rets, alpha=0.0)
        with pytest.raises(ValueError, match="max_weight"):
            compute_tail_risk_parity_weights(rets, alpha=0.95, max_weight=False)

    def test_optimize_alpha_portfolio_rejects_bool_rates_and_weights(self) -> None:
        rec = ScreenerRecord(
            rank=1,
            ticker="AAPL",
            exchange="XNAS",
            company_name="Apple",
            currency="USD",
            latest_price=180.0,
            expected_return_pct=1.2,
            directional_win_probability=60.0,
            conviction_label="BULLISH",
            cornish_fisher_var_pct=2.5,
            predicted_sharpe=0.5,
            horizon_sessions=5,
            model_family="linear",
        )
        with pytest.raises(ValueError, match="risk_free_rate"):
            optimize_alpha_portfolio([rec], risk_free_rate=True)
        with pytest.raises(ValueError, match="max_weight"):
            optimize_alpha_portfolio([rec], max_weight=True)
