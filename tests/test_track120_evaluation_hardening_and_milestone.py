"""Track 120 Milestone: Evaluation Engine Hardening (CPCV, Deflated Sharpe, Metrics)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.cpcv import (
    evaluate_cpcv_profile,
    generate_combinatorial_splits,
    get_train_test_purged_embargoed_indices,
)
from src.evaluation.deflated_sharpe import (
    compute_expected_maximum_sharpe,
    compute_min_track_record_length,
    compute_sharpe_standard_error,
    evaluate_deflated_sharpe_profile,
)
from src.evaluation.metrics import (
    calculate_diebold_mariano_test,
    calculate_directional_significance,
    calculate_information_ratio,
    calculate_mape,
)


def _sample_ohlcv(n: int = 220) -> pd.DataFrame:
    rng = np.random.default_rng(120)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n)))
    return pd.DataFrame(
        {
            "session_date": dates.strftime("%Y-%m-%d"),
            "open": close * (1.0 + rng.normal(0.0, 0.002, size=n)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(100_000, 500_000, size=n),
        }
    )


class TestCpcvHardening:
    """Verify non-bool integral/real guards and positive-price filtering in CPCV."""

    def test_purged_indices_rejects_bool_and_float(self) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            get_train_test_purged_embargoed_indices(True, [(0, 1)], 1, 1)
        with pytest.raises(ValueError, match="horizon_sessions"):
            get_train_test_purged_embargoed_indices(50, [(10, 20)], True, 1)
        with pytest.raises(ValueError, match="horizon_sessions"):
            get_train_test_purged_embargoed_indices(50, [(10, 20)], 1.5, 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="embargo_sessions"):
            get_train_test_purged_embargoed_indices(50, [(10, 20)], 1, False)

    def test_combinatorial_splits_rejects_bool_and_float(self) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            generate_combinatorial_splits(n_samples=100.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_groups"):
            generate_combinatorial_splits(n_samples=100, num_groups=True)
        with pytest.raises(ValueError, match="test_groups"):
            generate_combinatorial_splits(n_samples=100, test_groups=True)
        with pytest.raises(ValueError, match="horizon_sessions"):
            generate_combinatorial_splits(n_samples=100, horizon_sessions=True)
        with pytest.raises(ValueError, match="embargo_pct"):
            generate_combinatorial_splits(n_samples=100, embargo_pct=False)

    def test_evaluate_cpcv_profile_rejects_bool_params(self) -> None:
        df = _sample_ohlcv()
        with pytest.raises(ValueError, match="horizon_sessions"):
            evaluate_cpcv_profile("AAPL", df, horizon_sessions=True)
        with pytest.raises(ValueError, match="num_groups"):
            evaluate_cpcv_profile("AAPL", df, num_groups=True)
        with pytest.raises(ValueError, match="test_groups"):
            evaluate_cpcv_profile("AAPL", df, test_groups=True)
        with pytest.raises(ValueError, match="embargo_pct"):
            evaluate_cpcv_profile("AAPL", df, embargo_pct=False)
        with pytest.raises(ValueError, match="alpha"):
            evaluate_cpcv_profile("AAPL", df, alpha=True)

    def test_evaluate_cpcv_profile_filters_non_positive_prices(self) -> None:
        df = _sample_ohlcv(240)
        df.iloc[10, df.columns.get_loc("close")] = 0.0
        df.iloc[11, df.columns.get_loc("close")] = -5.0
        receipt = evaluate_cpcv_profile("AAPL", df, horizon_sessions=1, num_groups=4, test_groups=1)
        assert receipt.verify_integrity()
        assert np.isfinite(receipt.mean_model_mae)
        assert np.isfinite(receipt.mean_oos_sharpe_ratio)


class TestDeflatedSharpeHardening:
    """Verify non-bool bounds and complex-number risk-free-rate guard in DSR."""

    def test_low_level_dsr_functions_reject_bool_and_invalid_ints(self) -> None:
        with pytest.raises(ValueError, match="n_sessions"):
            compute_sharpe_standard_error(0.05, True, 0.0, 3.0)
        with pytest.raises(ValueError, match="num_trials"):
            compute_expected_maximum_sharpe(True, 0.01)
        with pytest.raises(ValueError, match="num_trials"):
            compute_expected_maximum_sharpe(0, 0.01)
        with pytest.raises(ValueError, match="trial_variance"):
            compute_expected_maximum_sharpe(10, True)
        with pytest.raises(ValueError, match="alpha"):
            compute_min_track_record_length(0.1, 0.0, 0.0, 3.0, alpha=True)

    def test_evaluate_dsr_profile_rejects_complex_risk_free_rate_and_bad_variance(self) -> None:
        rng = np.random.default_rng(120)
        rets = rng.normal(0.001, 0.01, size=100)
        with pytest.raises(ValueError, match="risk_free_rate_ann"):
            evaluate_deflated_sharpe_profile("AAPL", rets, risk_free_rate_ann=-1.0)
        with pytest.raises(ValueError, match="risk_free_rate_ann"):
            evaluate_deflated_sharpe_profile("AAPL", rets, risk_free_rate_ann=-1.5)
        with pytest.raises(ValueError, match="risk_free_rate_ann"):
            evaluate_deflated_sharpe_profile("AAPL", rets, risk_free_rate_ann=float("nan"))
        with pytest.raises(ValueError, match="trial_sr_variance"):
            evaluate_deflated_sharpe_profile("AAPL", rets, trial_sr_variance=-0.1)
        with pytest.raises(ValueError, match="trial_sr_variance"):
            evaluate_deflated_sharpe_profile("AAPL", rets, trial_sr_variance=float("nan"))
        with pytest.raises(ValueError, match="num_trials"):
            evaluate_deflated_sharpe_profile("AAPL", rets, num_trials=True)
        with pytest.raises(ValueError, match="num_trials"):
            evaluate_deflated_sharpe_profile("AAPL", rets, num_trials=0)
        with pytest.raises(ValueError, match="benchmark_sharpe_ann"):
            evaluate_deflated_sharpe_profile("AAPL", rets, benchmark_sharpe_ann=False)


class TestMetricsHardening:
    """Verify non-bool integral/real guards across core evaluation metrics."""

    def test_mape_and_information_ratio_reject_invalid_epsilon(self) -> None:
        a = np.array([100.0, 102.0, 105.0])
        b = np.array([101.0, 103.0, 104.0])
        with pytest.raises(ValueError, match="epsilon"):
            calculate_mape(a, b, epsilon=True)
        with pytest.raises(ValueError, match="epsilon"):
            calculate_information_ratio(a, b, b, epsilon=True)
        with pytest.raises(ValueError, match="epsilon"):
            calculate_information_ratio(a, b, b, epsilon=0.0)
        with pytest.raises(ValueError, match="epsilon"):
            calculate_information_ratio(a, b, b, epsilon=float("nan"))

    def test_diebold_mariano_and_directional_significance_reject_bool_and_float(self) -> None:
        orig = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        actual = np.array([101.0, 102.0, 101.0, 104.0, 105.0])
        pred = np.array([100.8, 101.9, 101.2, 103.8, 104.9])
        with pytest.raises(ValueError, match="horizon"):
            calculate_diebold_mariano_test(actual, pred, orig, horizon=True)
        with pytest.raises(ValueError, match="horizon"):
            calculate_diebold_mariano_test(actual, pred, orig, horizon=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alpha"):
            calculate_diebold_mariano_test(actual, pred, orig, alpha=True)
        with pytest.raises(ValueError, match="alpha"):
            calculate_directional_significance(orig, actual, pred, alpha=True)
