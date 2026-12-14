"""Track 26 regression tests for screener edge guards and core analytics AST hygiene."""

import ast
import builtins
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest

from src.analytics.screener import screen_asset_universe

ROOT = Path(__file__).resolve().parent.parent
CORE_ANALYTICS_FILES = [
    "backtester.py",
    "calibration.py",
    "drift.py",
    "eda.py",
    "portfolio.py",
    "probability.py",
    "regime.py",
    "risk.py",
    "screener.py",
]


def test_screener_rejects_invalid_horizon_and_skips_non_positive_latest_price():
    with pytest.raises(ValueError, match="horizon_sessions"):
        screen_asset_universe(horizon_sessions=0)

    stocks_df = pd.DataFrame(
        [{"ticker": "BAD", "exchange": "XNYS", "company_name": "Bad Corp", "currency": "USD"}]
    )
    dates = pd.bdate_range("2025-01-02", periods=60).strftime("%Y-%m-%d").tolist()
    obs_df = pd.DataFrame(
        {
            "session_date": dates,
            "open": [100.0] * 59 + [0.0],
            "high": [101.0] * 59 + [0.0],
            "low": [99.0] * 59 + [0.0],
            "close": [100.0] * 59 + [0.0],
            "adj_close": [100.0] * 59 + [0.0],
            "volume": [100000] * 60,
        }
    )
    with patch("src.analytics.screener.get_all_stocks", return_value=stocks_df), patch(
        "src.analytics.screener.get_observations", return_value=obs_df
    ):
        results = screen_asset_universe(horizon_sessions=5, model_family="linear")
        assert results == []


def test_core_analytics_modules_have_zero_unused_imports_and_zero_undefined_names():
    bi = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
    unused_offenders: dict[str, list[str]] = {}
    undef_offenders: dict[str, list[str]] = {}

    for fname in CORE_ANALYTICS_FILES:
        p = ROOT / "src" / "analytics" / fname
        tree = ast.parse(p.read_text(encoding="utf-8"))
        real_used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        used_with_str = set(real_used)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                for tok in n.value.replace("[", " ").replace("]", " ").replace(",", " ").split():
                    used_with_str.add(tok)

        unused = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = alias.asname or alias.name.split(".")[0]
                    if nm not in used_with_str:
                        unused.append(nm)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                for alias in node.names:
                    nm = alias.asname or alias.name
                    if nm not in used_with_str:
                        unused.append(nm)
        if unused:
            unused_offenders[fname] = unused

        defined = set(bi)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    defined.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    defined.add(alias.asname or alias.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
                if hasattr(node, "args"):
                    for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                        defined.add(arg.arg)
                    if node.args.vararg:
                        defined.add(node.args.vararg.arg)
                    if node.args.kwarg:
                        defined.add(node.args.kwarg.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
            elif isinstance(node, ast.arg):
                defined.add(node.arg)

        undef = sorted(real_used - defined)
        if undef:
            undef_offenders[fname] = undef

    assert unused_offenders == {}, f"Unused top-level imports in core analytics: {unused_offenders}"
    assert undef_offenders == {}, f"Undefined names in core analytics: {undef_offenders}"
