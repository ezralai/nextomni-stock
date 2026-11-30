"""Regression tests for Track 1: Zero-Leakage Purged Walk-Forward, Stacking OOF Fidelity,
Diebold-Mariano / Directional Significance, and Microstructure Feature Integration.
"""

from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    calculate_diebold_mariano_test,
    calculate_directional_significance,
)
from src.evaluation.validation import WalkForwardValidator
from src.features.builder import ALL_FEATURE_COLUMNS, build_feature_matrix
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.multi_horizon import MultiHorizonForecaster
from src.models.stacking import StackingForecaster


def _make_synthetic_ohlcv(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    returns = rng.normal(0.0005, 0.014, size=n)
    prices = [100.0]
    for r in returns[1:]:
        prices.append(prices[-1] * (1.0 + r))
    volumes = [500_000 + int(abs(r) * 1_000_000) for r in returns]

    return pd.DataFrame(
        {
            "ticker": ["TEST"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": dates,
            "open": prices,
            "high": [p * 1.012 for p in prices],
            "low": [p * 0.988 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": volumes,
            "data_status": ["END_OF_DAY"] * n,
            "provider": ["Mock"] * n,
        }
    )


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_walk_forward_validator_strictly_purges_overlapping_targets(
    monkeypatch: pytest.MonkeyPatch, horizon: int
) -> None:
    """Prove every training row i at test origin t satisfies i + horizon <= t."""
    df = _make_synthetic_ohlcv(n=120)
    feature_df, _ = build_feature_matrix(df, include_target=True, horizon_sessions=horizon)
    valid_df = feature_df.dropna(subset=["target_price"]).reset_index(drop=True)

    recorded_train_lengths: List[int] = []
    orig_fit = LinearRegressionForecaster.fit

    def spy_fit(self, X, y_target_price, p_origin, **kwargs):
        recorded_train_lengths.append(len(X))
        return orig_fit(self, X, y_target_price, p_origin, **kwargs)

    monkeypatch.setattr(LinearRegressionForecaster, "fit", spy_fit)

    min_train = 30
    validator = WalkForwardValidator(min_train_sessions=min_train, step_size=3)
    report = validator.evaluate(df, horizon_sessions=horizon, alpha=1.0)

    expected_purge = max(0, horizon - 1)
    assert report["purge_gap"] == expected_purge
    assert "dm_test" in report
    assert "directional_significance" in report

    # Exclude the final full-dataset fit at the end of evaluate()
    wf_train_lengths = recorded_train_lengths[:-1]
    expected_test_indices = list(range(min_train + expected_purge, len(valid_df), 3))
    assert len(wf_train_lengths) == len(expected_test_indices)

    for train_len, test_idx in zip(wf_train_lengths, expected_test_indices):
        max_train_idx = train_len - 1
        assert max_train_idx + horizon <= test_idx, (
            f"Leakage detected: train row {max_train_idx} target at {max_train_idx + horizon} "
            f"> test origin {test_idx}"
        )
        # Also verify actual calendar date ordering
        assert valid_df.iloc[max_train_idx]["target_session_date"] <= valid_df.iloc[test_idx]["session_date"]


def test_multi_horizon_walk_forward_purging_and_step_size() -> None:
    """Verify MultiHorizonForecaster enforces purge_gap and respects step_size."""
    df = _make_synthetic_ohlcv(n=130)
    mh = MultiHorizonForecaster(model_family="linear", alpha=1.0)

    res_s1 = mh.evaluate_walk_forward_all(df, min_train_sessions=30, step_size=1)
    res_s5 = mh.evaluate_walk_forward_all(df, min_train_sessions=30, step_size=5)

    assert res_s1["1_SESSION"]["purge_gap"] == 0
    assert res_s1["5_SESSIONS"]["purge_gap"] == 4
    assert res_s1["21_SESSIONS"]["purge_gap"] == 20

    for h_key in ["1_SESSION", "5_SESSIONS", "21_SESSIONS"]:
        assert res_s5[h_key]["step_size"] == 5
        assert res_s5[h_key]["walk_forward_steps"] < res_s1[h_key]["walk_forward_steps"]
        assert "dm_test" in res_s5[h_key]
        assert "directional_significance" in res_s5[h_key]


def test_stacking_oof_propagates_hyperparameters_and_purge_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify StackingForecaster clones exact parent hyperparameters and purges OOF folds."""
    rng = np.random.default_rng(11)
    n = 100
    X = pd.DataFrame({"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)})
    p = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    y = p * (1.0 + 0.005 * X["f1"].values + rng.normal(0, 0.01, n))

    parent_lin = LinearRegressionForecaster(alpha=7.5)
    parent_gb = GradientBoostingForecaster(
        max_depth=1,
        min_samples_leaf=30,
        l2_regularization=20.0,
        max_iter=20,
        random_state=99,
    )
    stacker = StackingForecaster(
        linear_forecaster=parent_lin,
        gb_forecaster=parent_gb,
        n_splits=3,
        min_fold_size=25,
        purge_gap=4,
    )

    cloned_configs: List[Tuple[float, int, int, float, int]] = []
    fold_train_sizes: List[int] = []

    orig_clone = stacker._clone_base_learners

    def spy_clone():
        fl, fg = orig_clone()
        cloned_configs.append(
            (fl.alpha, fg.max_depth, fg.min_samples_leaf, fg.l2_regularization, fg.max_iter)
        )
        orig_lin_fit = fl.fit

        def spy_lin_fit(X_sub, y_sub, p_sub, **kw):
            fold_train_sizes.append(len(X_sub))
            return orig_lin_fit(X_sub, y_sub, p_sub, **kw)

        fl.fit = spy_lin_fit  # type: ignore[method-assign]
        return fl, fg

    monkeypatch.setattr(stacker, "_clone_base_learners", spy_clone)

    stacker.fit(X, y, p, fit_quantiles=False)

    assert len(cloned_configs) == 3
    for cfg in cloned_configs:
        assert cfg == (7.5, 1, 30, 20.0, 20)

    # First validation fold starts at min_fold_size + purge_gap = 29,
    # so purged training length for fold 0 must be 29 - 4 = 25 (strictly < val_start)
    assert fold_train_sizes[0] == 25
    assert all(sz >= 25 for sz in fold_train_sizes)


def test_diebold_mariano_and_directional_significance() -> None:
    """Verify DM test with HAC variance and exact binomial directional significance."""
    rng = np.random.default_rng(42)
    n = 80
    origin = np.full(n, 100.0)
    actual = 100.0 + rng.normal(0.5, 2.0, size=n)

    # Superior model: tiny error around actual
    good_pred = actual + rng.normal(0.0, 0.2, size=n)
    dm_good = calculate_diebold_mariano_test(actual, good_pred, origin, horizon=5, loss="mae")
    assert dm_good["dm_stat"] < -2.0
    assert dm_good["one_sided_p_value"] < 0.05
    assert dm_good["statistically_significant"] is True

    # Identical predictions -> degenerate zero variance guarded cleanly
    dm_tie = calculate_diebold_mariano_test(actual, origin, origin, horizon=5, loss="mae")
    assert dm_tie["dm_stat"] == 0.0
    assert dm_tie["p_value"] == 1.0
    assert dm_tie["statistically_significant"] is False

    # Directional binomial significance
    dir_good = calculate_directional_significance(origin, actual, good_pred)
    assert dir_good["p_value"] < 0.05
    assert dir_good["statistically_significant"] is True


def test_multi_horizon_microstructure_profile_roundtrip(tmp_path: Path) -> None:
    """Verify opt-in include_microstructure=True trains 14 features and persists across save/load."""
    df = _make_synthetic_ohlcv(n=100)
    mh = MultiHorizonForecaster(model_family="linear", include_microstructure=True)
    mh.fit(df)

    coefs = mh.get_feature_importances("1_SESSION")
    assert set(ALL_FEATURE_COLUMNS).issubset(set(coefs.keys()))

    mh.save_models(tmp_path, ticker="TEST")
    loaded = MultiHorizonForecaster.load_models(tmp_path, ticker="TEST")
    assert loaded.include_microstructure is True

    preds = loaded.predict_all_horizons(df, ticker="TEST", exchange="XNYS")
    assert len(preds) == 3
    for h_key in ["1_SESSION", "5_SESSIONS", "21_SESSIONS"]:
        assert preds[h_key]["predicted_price"] > 0
