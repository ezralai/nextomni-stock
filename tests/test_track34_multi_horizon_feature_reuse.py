"""Track 34 regression tests for single-pass feature reuse in MultiHorizonForecaster."""

from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from src.features.builder import build_feature_matrix as real_build_feature_matrix
from src.models.linear_model import LinearRegressionForecaster
from src.models.multi_horizon import MultiHorizonForecaster


def _make_sample_df(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(34)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame(
        {
            "session_date": dates,
            "open": prices * 0.998,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "close": prices,
            "adj_close": prices,
            "volume": rng.integers(500_000, 2_000_000, size=n).astype(float),
        }
    )


def test_multi_horizon_fit_and_walk_forward_build_features_only_once():
    df = _make_sample_df(180)
    forecaster = MultiHorizonForecaster(model_family="linear", alpha=1.0)

    with patch(
        "src.models.multi_horizon.build_feature_matrix",
        wraps=real_build_feature_matrix,
    ) as spy_build:
        forecaster.fit(df)
        assert spy_build.call_count == 1

    with patch(
        "src.models.multi_horizon.build_feature_matrix",
        wraps=real_build_feature_matrix,
    ) as spy_build:
        wf = forecaster.evaluate_walk_forward_all(df, min_train_sessions=100, step_size=5)
        assert spy_build.call_count == 1
        assert set(wf.keys()) == {"1_SESSION", "5_SESSIONS", "21_SESSIONS"}


def test_single_pass_feature_reuse_matches_direct_horizon_fit_bit_for_bit():
    df = _make_sample_df(140)
    mh = MultiHorizonForecaster(model_family="linear", alpha=1.0).fit(df)

    for h_key, h_sessions in mh.horizons_map.items():
        feat_df, cols = real_build_feature_matrix(df, include_target=True, horizon_sessions=h_sessions)
        trainable = feat_df.dropna(subset=["target_price"]).reset_index(drop=True)
        standalone = LinearRegressionForecaster(alpha=1.0).fit(
            trainable[cols], trainable["target_price"], trainable["adj_close"]
        )
        assert mh.models[h_key].get_coefficients() == pytest.approx(
            standalone.get_coefficients(), abs=1e-12
        )
