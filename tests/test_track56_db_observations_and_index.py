"""Track 56 regression tests: SQLite observation validation, date range guards, and payload index."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.db import (
    get_connection,
    get_observations,
    init_db,
    save_observations,
    upsert_stock,
)
from src.security.validators import SecurityValidationError


def _make_obs(open_p=100.0, volume=10000) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["JPM"],
            "exchange": ["XNYS"],
            "session_date": ["2025-01-08"],
            "open": [open_p],
            "high": [102.0],
            "low": [99.0],
            "close": [101.0],
            "adj_close": [101.0],
            "volume": [volume],
            "data_status": ["END_OF_DAY"],
            "provider": ["Test"],
        }
    )


def test_init_db_creates_raw_payloads_retrieved_index(tmp_path: Path) -> None:
    """init_db creates idx_raw_payloads_retrieved to accelerate prune_raw_payloads."""
    db_file = tmp_path / "idx_t56.db"
    init_db(db_file)
    conn = get_connection(db_file)
    try:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index';"
            ).fetchall()
        }
    finally:
        conn.close()
    assert "idx_raw_payloads_retrieved" in indexes


def test_save_observations_rejects_corrupt_prices_and_negative_volume(tmp_path: Path) -> None:
    """Direct save_observations calls reject NaN/Inf/non-positive prices and negative volume."""
    db_file = tmp_path / "obs_t56.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan", "USD", "America/New_York", db_path=db_file)

    with pytest.raises(SecurityValidationError, match="must be finite"):
        save_observations(_make_obs(open_p=float("nan")), db_path=db_file)
    with pytest.raises(SecurityValidationError, match="strictly positive"):
        save_observations(_make_obs(open_p=0.0), db_path=db_file)
    with pytest.raises(SecurityValidationError, match="non-negative"):
        save_observations(_make_obs(volume=-500), db_path=db_file)

    # Float-string volume is parsed cleanly
    assert save_observations(_make_obs(volume="12500.0"), db_path=db_file) == 1


def test_get_observations_validates_date_format_and_order(tmp_path: Path) -> None:
    """get_observations validates ISO YYYY-MM-DD dates and rejects inverted start_date > end_date."""
    db_file = tmp_path / "dates_t56.db"
    init_db(db_file)

    with pytest.raises(SecurityValidationError, match="Invalid date format"):
        get_observations("JPM", start_date="01-08-2025", db_path=db_file)
    with pytest.raises(ValueError, match="cannot be after"):
        get_observations("JPM", start_date="2025-02-01", end_date="2025-01-01", db_path=db_file)
