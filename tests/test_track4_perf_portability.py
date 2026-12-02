"""Regression tests for Track 4: vectorized SQLite bulk ingestion, cached exchange
calendars, and cross-platform test subprocess portability.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

from src.data.db import (
    get_observations,
    init_db,
    save_corporate_actions,
    save_observations,
    upsert_stock,
)
from src.data.session_status import get_exchange_calendar


def test_zero_hardcoded_linux_venv_paths_in_tests() -> None:
    """Ensure no test file hardcodes Linux-only .venv/bin/python paths."""
    tests_dir = Path(__file__).resolve().parent
    pat = re.compile(r'(["\'])\.venv/bin/python3?\1')
    offenders = []
    for f in sorted(tests_dir.glob("*.py")):
        if f.name == Path(__file__).name:
            continue
        if pat.search(f.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(f.name)
    assert offenders == [], f"Found Linux-only venv paths in: {offenders}"


def test_bulk_save_observations_and_corporate_actions_idempotency(tmp_path: Path) -> None:
    """Verify executemany bulk upserts handle NumPy scalars and idempotent updates cleanly."""
    db_file = tmp_path / "bulk_test.db"
    init_db(db_file)
    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_file)

    n = 250
    dates = pd.date_range("2024-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = np.linspace(150.0, 200.0, n)
    obs_df = pd.DataFrame(
        {
            "ticker": ["JPM"] * n,
            "exchange": ["XNYS"] * n,
            "session_date": dates,
            "open": prices,
            "high": prices * 1.01,
            "low": prices * 0.99,
            "close": prices,
            "adj_close": prices,
            "volume": np.full(n, 1_500_000, dtype=np.int64),
            "data_status": ["END_OF_DAY"] * n,
            "provider": ["Mock"] * n,
        }
    )

    inserted = save_observations(obs_df, db_path=db_file)
    assert inserted == n

    # Idempotent upsert with updated close on last row
    obs_df.loc[obs_df.index[-1], "close"] = 205.5
    obs_df.loc[obs_df.index[-1], "adj_close"] = 205.5
    updated = save_observations(obs_df, db_path=db_file)
    assert updated == n

    loaded = get_observations("JPM", db_path=db_file)
    assert len(loaded) == n
    assert float(loaded.iloc[-1]["adj_close"]) == 205.5
    assert int(loaded.iloc[0]["volume"]) == 1_500_000

    # Corporate actions bulk upsert
    actions_df = pd.DataFrame(
        {
            "action_type": ["dividend", "split"],
            "action_date": ["2024-06-01", "2024-09-01"],
            "value": np.array([1.25, 2.0], dtype=np.float64),
        }
    )
    assert save_corporate_actions("JPM", actions_df, db_path=db_file) == 2
    assert save_corporate_actions("JPM", actions_df, db_path=db_file) == 2


def test_get_exchange_calendar_returns_cached_singleton() -> None:
    """Verify get_exchange_calendar caches exchange_calendars instances."""
    cal_a = get_exchange_calendar("XNYS")
    cal_b = get_exchange_calendar("XNYS")
    assert cal_a is cal_b
