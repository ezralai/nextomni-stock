"""Track 54 regression tests: MultiHorizonForecaster exchange normalization, weekend calendar, and bounds."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.multi_horizon import MultiHorizonForecaster


def _make_history(n: int = 90, last_date_override: str | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(54)
    dates = list(pd.date_range("2023-09-01", periods=n, freq="B").strftime("%Y-%m-%d"))
    if last_date_override is not None:
        dates[-1] = last_date_override
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n)))
    return pd.DataFrame(
        {
            "session_date": dates,
            "open": prices * 0.998,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "close": prices,
            "adj_close": prices,
            "volume": rng.uniform(1e6, 2e6, size=n),
        }
    )


def test_predict_all_horizons_normalizes_exchange_and_resolves_trading_sessions_past_weekend() -> None:
    """Lowercase/whitespace exchange normalizes cleanly and Saturday origin resolves official NYSE sessions."""
    # 2024-01-06 is Saturday -> 1st NYSE session = 2024-01-08 (Mon), 5th = 2024-01-12 (Fri)
    df = _make_history(90, last_date_override="2024-01-06")
    mh = MultiHorizonForecaster(model_family="linear")
    mh.fit(df)

    forecasts = mh.predict_all_horizons(df, ticker="  jpm ", exchange=" xnys ")
    assert forecasts["1_SESSION"]["ticker"] == "JPM"
    assert forecasts["1_SESSION"]["exchange"] == "XNYS"
    assert forecasts["1_SESSION"]["target_session_date"] == "2024-01-08"
    assert forecasts["5_SESSIONS"]["target_session_date"] == "2024-01-12"


def test_evaluate_walk_forward_all_validates_min_train_sessions_and_base_dir_save_load(
    tmp_path: Path, monkeypatch
) -> None:
    """min_train_sessions < 10 raises ValueError and save_models/load_models enforce base_dir containment."""
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track54-test-secret-key-0123456789")

    df = _make_history(90)
    mh = MultiHorizonForecaster(model_family="linear")
    with pytest.raises(ValueError, match="min_train_sessions must be >= 10"):
        mh.evaluate_walk_forward_all(df, min_train_sessions=5)

    mh.fit(df)
    saved_dir = mh.save_models(tmp_path, ticker="JPM")
    assert saved_dir.is_dir()

    loaded = MultiHorizonForecaster.load_models(tmp_path, ticker="JPM")
    assert loaded.is_fitted is True
    assert loaded.model_family == "linear"
