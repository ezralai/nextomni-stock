"""Track 52 regression tests: PersistenceBaselineModel & SystemHealthAudit hardening."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.db import init_db, save_observations, upsert_stock
from src.models.baseline import PersistenceBaselineModel
from src.security.health import run_system_health_audit


def test_baseline_forecast_normalizes_inputs_and_advances_horizon_past_weekend(tmp_path: Path) -> None:
    """Lowercase ticker/exchange normalize cleanly and 5-session horizon from Saturday advances 5 sessions."""
    db_file = tmp_path / "baseline_t52.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan", "USD", "America/New_York", db_path=db_file)

    # 2024-01-06 is a Saturday (non-session date)
    obs = pd.DataFrame(
        {
            "ticker": ["JPM"],
            "exchange": ["XNYS"],
            "session_date": ["2024-01-06"],
            "open": [170.0],
            "high": [172.0],
            "low": [169.0],
            "close": [171.0],
            "adj_close": [171.0],
            "volume": [1000000],
            "data_status": ["END_OF_DAY"],
            "provider": ["Test"],
        }
    )
    save_observations(obs, db_path=db_file)

    model = PersistenceBaselineModel()
    fc = model.generate_future_forecast(
        ticker="  jpm ",
        exchange=" xnys ",
        horizon_sessions=5,
        db_path=db_file,
    )
    assert fc["ticker"] == "JPM"
    assert fc["exchange"] == "XNYS"
    # 5 NYSE trading sessions after Saturday 2024-01-06: Mon 8, Tue 9, Wed 10, Thu 11, Fri 12 -> 2024-01-12
    assert fc["target_session_date"] == "2024-01-12"


def test_baseline_predict_missing_col_and_corrupt_origin_price(tmp_path: Path, monkeypatch) -> None:
    """Missing price column raises ValueError; non-positive latest price raises ValueError."""
    model = PersistenceBaselineModel()
    with pytest.raises(ValueError, match="not found"):
        model.predict(pd.DataFrame({"close": [100.0]}), price_col="adj_close")

    monkeypatch.setattr(
        "src.models.baseline.get_observations",
        lambda ticker, db_path=None: pd.DataFrame({"session_date": ["2024-01-08"], "adj_close": [0.0]}),
    )
    with pytest.raises(ValueError, match="finite and > 0"):
        model.generate_future_forecast("JPM", "XNYS", horizon_sessions=1, db_path=tmp_path / "x.db")


def test_system_health_audit_flags_corrupt_or_short_hmac_secret(tmp_path: Path, monkeypatch) -> None:
    """System health fails on control chars in NEXTOMNI_STOCK_HMAC_SECRET and warns on short secrets."""
    db_file = tmp_path / "health_t52.db"
    models_dir = tmp_path / "empty_models"
    models_dir.mkdir()
    init_db(db_file)

    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "short-key")
    warn_receipt = run_system_health_audit(db_path=db_file, models_dir=models_dir)
    assert warn_receipt.secret_hygiene == "WARN"
    assert warn_receipt.is_healthy is True

    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "bad-secret-with-newline\n")
    fail_receipt = run_system_health_audit(db_path=db_file, models_dir=models_dir)
    assert fail_receipt.secret_hygiene == "FAIL"
    assert fail_receipt.is_healthy is False
    assert "control characters" in fail_receipt.summary
