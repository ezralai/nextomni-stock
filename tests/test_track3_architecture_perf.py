"""Regression tests for Track 3: SQLite WAL/aggregation, deferred dashboard init_db,
modular dashboard tab decomposition, and core CLI re-export compatibility.
"""

import argparse
import importlib
from pathlib import Path
import sys
import pandas as pd
import pytest

from src.data.db import (
    get_connection,
    get_stocks_with_observation_stats,
    init_db,
    save_observations,
    upsert_stock,
)


def test_sqlite_wal_mode_and_normal_synchronous(tmp_path: Path) -> None:
    """Verify disk SQLite connections enable WAL journal mode and NORMAL synchronous."""
    db_file = tmp_path / "wal_check.db"
    init_db(db_file)

    conn = get_connection(db_file)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    finally:
        conn.close()

    assert str(journal_mode).lower() == "wal"
    assert int(synchronous) == 1  # NORMAL
    assert int(foreign_keys) == 1


def test_get_stocks_with_observation_stats_single_query_and_zero_obs(tmp_path: Path) -> None:
    """Verify aggregated stats query handles stocks with and without observations accurately."""
    db_file = tmp_path / "stats_check.db"
    init_db(db_file)

    upsert_stock("JPM", "XNYS", "JPMorgan Chase", "USD", "America/New_York", db_path=db_file)
    upsert_stock("KO", "XNYS", "Coca-Cola", "USD", "America/New_York", db_path=db_file)

    obs_df = pd.DataFrame(
        {
            "ticker": ["JPM"] * 3,
            "exchange": ["XNYS"] * 3,
            "session_date": ["2026-01-02", "2026-01-05", "2026-01-06"],
            "open": [200.0, 201.0, 202.0],
            "high": [202.0, 203.0, 204.0],
            "low": [199.0, 200.0, 201.0],
            "close": [201.0, 202.0, 203.0],
            "adj_close": [201.0, 202.0, 203.0],
            "volume": [1_000_000, 1_100_000, 1_200_000],
            "data_status": ["END_OF_DAY"] * 3,
            "provider": ["Mock"] * 3,
        }
    )
    save_observations(obs_df, db_path=db_file)

    stats = get_stocks_with_observation_stats(db_path=db_file)
    by_ticker = {r["ticker"]: r for r in stats}

    assert set(by_ticker.keys()) == {"JPM", "KO"}
    assert by_ticker["JPM"]["session_count"] == 3
    assert by_ticker["JPM"]["min_date"] == "2026-01-02"
    assert by_ticker["JPM"]["max_date"] == "2026-01-06"
    assert by_ticker["KO"]["session_count"] == 0
    assert by_ticker["KO"]["min_date"] == "N/A"
    assert by_ticker["KO"]["max_date"] == "N/A"


def test_status_command_uses_single_aggregated_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify status_command delegates to get_stocks_with_observation_stats (zero N+1)."""
    from src.cli_commands import core as cli_core

    db_file = tmp_path / "cli_status.db"
    init_db(db_file)
    upsert_stock("WMT", "XNYS", "Walmart", "USD", "America/New_York", db_path=db_file)

    call_count = 0

    def spy_stats():
        nonlocal call_count
        call_count += 1
        return get_stocks_with_observation_stats(db_path=db_file)

    monkeypatch.setattr(cli_core, "init_db", lambda: None)
    monkeypatch.setattr(cli_core, "get_stocks_with_observation_stats", spy_stats)

    cli_core.status_command(argparse.Namespace())
    captured = capsys.readouterr().out

    assert call_count == 1
    assert "WMT" in captured
    assert "XNYS" in captured


def test_dashboard_app_defers_init_db_and_exposes_modular_tabs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify importing src.dashboard.app does not invoke init_db() and all 5 tab modules exist."""
    import src.data.db as db_mod

    init_calls = 0

    def spy_init_db(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1

    monkeypatch.setattr(db_mod, "init_db", spy_init_db)
    sys.modules.pop("src.dashboard.app", None)
    app_mod = importlib.import_module("src.dashboard.app")

    assert init_calls == 0, "init_db() must not run at import time in src.dashboard.app"
    assert hasattr(app_mod, "render_dashboard")
    assert hasattr(app_mod, "_ensure_db_initialized")

    # Verify all 5 modular tab renderers are importable
    tab_modules = [
        ("src.dashboard.tabs.live_monitor", "render_live_monitor_tab"),
        ("src.dashboard.tabs.analytics_eda", "render_analytics_eda_tab"),
        ("src.dashboard.tabs.forecasting", "render_forecasting_tab"),
        ("src.dashboard.tabs.audit_log", "render_audit_log_tab"),
        ("src.dashboard.tabs.model_performance", "render_model_performance_tab"),
    ]
    for mod_path, fn_name in tab_modules:
        mod = importlib.import_module(mod_path)
        assert callable(getattr(mod, fn_name))


def test_cli_core_commands_reexported_for_backward_compatibility() -> None:
    """Verify all 14 extracted core CLI commands remain importable from both src.cli and src.cli_commands.core."""
    import src.cli as cli_mod
    import src.cli_commands.core as core_mod

    core_names = [
        "sync_command",
        "status_command",
        "analyze_command",
        "forecast_baseline_command",
        "train_linear_command",
        "train_all_horizons_command",
        "predict_command",
        "evaluate_pending_command",
        "list_predictions_command",
        "monitor_command",
        "session_status_command",
        "daemon_reconcile_command",
        "verify_audit_command",
        "backup_db_command",
    ]
    for name in core_names:
        assert hasattr(core_mod, name)
        assert getattr(cli_mod, name) is getattr(core_mod, name)
