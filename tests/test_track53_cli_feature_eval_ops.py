"""Track 53 regression tests: Feature & evaluation CLI command extraction and parity."""

import argparse
import json
import numpy as np
import pandas as pd

import src.cli as cli_mod
import src.cli_commands.feature_eval_ops as feat_eval_mod


def test_cli_reexports_all_feature_eval_commands() -> None:
    """All 8 extracted feature/evaluation CLI commands remain identically re-exported on src.cli."""
    names = [
        "liquidity_report_command",
        "crps_eval_command",
        "toxicity_report_command",
        "wavelet_denoise_command",
        "fracdiff_command",
        "mrmr_select_command",
        "deflated_sharpe_command",
        "cpcv_validate_command",
    ]
    for name in names:
        assert getattr(cli_mod, name) is getattr(feat_eval_mod, name)


def test_deflated_sharpe_command_sorts_unsorted_observations(monkeypatch, capsys) -> None:
    """deflated_sharpe_command sorts unsorted DB observations chronologically before pct_change."""
    rng = np.random.default_rng(53)
    n = 40
    dates = pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d").tolist()
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.01, size=n)))
    df_sorted = pd.DataFrame({"session_date": dates, "adj_close": prices})
    df_reversed = df_sorted.iloc[::-1].reset_index(drop=True)

    args = argparse.Namespace(ticker="AAPL", trials=5, benchmark_sr=0.0, risk_free_rate=0.04, json=True)

    monkeypatch.setattr("src.data.db.get_observations", lambda ticker: df_sorted)
    cli_mod.deflated_sharpe_command(args)
    out_sorted = json.loads(capsys.readouterr().out)

    monkeypatch.setattr("src.data.db.get_observations", lambda ticker: df_reversed)
    cli_mod.deflated_sharpe_command(args)
    out_reversed = json.loads(capsys.readouterr().out)

    assert out_sorted["annualized_sharpe_ratio"] == out_reversed["annualized_sharpe_ratio"]
    assert out_sorted["deflated_sharpe_ratio"] == out_reversed["deflated_sharpe_ratio"]
