"""Regression tests for Track 7: Purged Backtester Execution Alignment,
Multi-Horizon Zero-Leakage, and Full Model-Family Parity in Backtester & Screener.
"""

from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import pytest

from src.analytics.backtester import run_forecast_backtest
from src.analytics.screener import screen_asset_universe
from src.data.db import init_db, save_observations, upsert_stock
from src.features.builder import build_feature_matrix
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.base_model import BaseForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.stacking import StackingForecaster


def _make_ohlcv(n: int = 110, drift: float = 0.002, sigma: float = 0.012, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    rets = rng.normal(drift, sigma, size=n)
    prices = [100.0]
    for r in rets[1:]:
        prices.append(prices[-1] * (1.0 + r))
    return pd.DataFrame(
        {
            "ticker": ["TEST"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": dates,
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": [100_000] * n,
            "data_status": ["END_OF_DAY"] * n,
            "provider": ["Mock"] * n,
        }
    )


def test_backtester_purges_multi_horizon_overlapping_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove every backtest step t at horizon=5 satisfies max_train_idx + 5 <= t."""
    df = _make_ohlcv(n=100)
    horizon = 5
    min_train = 25

    feat_df, feat_cols = build_feature_matrix(df, include_target=True, horizon_sessions=horizon)
    valid_df = feat_df.dropna(subset=feat_cols).reset_index(drop=True)

    recorded_train_max: List[int] = []
    orig_fit = LinearRegressionForecaster.fit

    def spy_fit(self, X, y_target_price, p_origin, **kw):
        recorded_train_max.append(int(X.index.max()))
        return orig_fit(self, X, y_target_price, p_origin, **kw)

    monkeypatch.setattr(LinearRegressionForecaster, "fit", spy_fit)

    res = run_forecast_backtest(
        df,
        horizon_sessions=horizon,
        fee_bps=0.0,
        min_train_sessions=min_train,
        model_family="linear",
    )
    purge_gap = horizon - 1
    expected_t = list(range(min_train + purge_gap, len(valid_df) - horizon))

    assert len(recorded_train_max) == len(expected_t)
    assert len(res.equity_df) == len(expected_t)

    for max_tr_idx, t in zip(recorded_train_max, expected_t):
        assert max_tr_idx + horizon <= t, (
            f"Backtest leakage: train row {max_tr_idx} target at {max_tr_idx + horizon} > origin {t}"
        )


def test_backtester_applies_target_position_without_stale_lag() -> None:
    """Verify entry signal at t immediately earns target_position * realized_return - cost."""
    # Strictly rising prices (+1% every session)
    n = 65
    dates = pd.date_range("2024-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = [100.0 * (1.01 ** i) for i in range(n)]
    df = pd.DataFrame(
        {
            "ticker": ["UP"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": dates,
            "open": prices,
            "high": [p * 1.005 for p in prices],
            "low": [p * 0.995 for p in prices],
            "close": prices,
            "adj_close": prices,
            "volume": [100_000] * n,
            "data_status": ["END_OF_DAY"] * n,
            "provider": ["Mock"] * n,
        }
    )

    class AlwaysBullishForecaster(BaseForecaster):
        @property
        def model_name(self) -> str:
            return "AlwaysBullish"

        def fit(self, X, y_target_price, p_origin, **kwargs):
            self._fitted = True
            return self

        def predict(self, X, p_origin):
            return np.asarray([float(p_origin) * 1.05])

        def predict_interval(self, X, p_origin, confidence_level=0.80):
            p = self.predict(X, p_origin)
            return p, p * 0.99, p * 1.01

        def save(self, filepath):
            return Path(filepath)

        @classmethod
        def load(cls, filepath):
            return cls()

    res = run_forecast_backtest(
        df,
        forecaster=AlwaysBullishForecaster(),
        horizon_sessions=1,
        fee_bps=10.0,  # 0.10% one-way
        min_train_sessions=25,
        sizing_mode="fixed",
    )

    # First step enters target_position=1.0: must earn +1.0% - 0.10% = +0.90% immediately (NOT 0 - 0.10%!)
    first_row = res.equity_df.iloc[0]
    assert first_row["position"] == 1.0
    assert np.isclose(first_row["strategy_return_pct"], 0.90, atol=1e-4)


@pytest.mark.parametrize(
    "family,expected_cls",
    [
        ("stacking", StackingForecaster),
        ("adaptive_ensemble", RegimeAdaptiveForecaster),
    ],
)
def test_backtester_and_screener_dispatch_all_model_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, expected_cls
) -> None:
    """Verify stacking and adaptive_ensemble instantiate their true classes in backtester & screener."""
    db_file = tmp_path / f"screen_{family}.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_file)
    df = _make_ohlcv(n=95)
    df["ticker"] = "JPM"
    save_observations(df, db_path=db_file)

    fitted_classes: List[type] = []
    orig_fit = expected_cls.fit

    def spy_fit(self, *args, **kwargs):
        fitted_classes.append(type(self))
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(expected_cls, "fit", spy_fit)

    # 1. Screener
    records = screen_asset_universe(
        db_path=db_file, horizon_sessions=5, model_family=family, min_observations=40
    )
    assert len(records) == 1
    assert records[0].model_family == family
    assert expected_cls in fitted_classes

    # 2. Backtester
    fitted_classes.clear()
    res = run_forecast_backtest(
        df, horizon_sessions=1, min_train_sessions=65, model_family=family
    )
    assert len(res.equity_df) > 0
    assert expected_cls in fitted_classes
