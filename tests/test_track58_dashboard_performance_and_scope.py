"""Track 58 regression tests: Function-scoped NameError AST gate & model_performance caching."""

import ast
import builtins
from pathlib import Path
from typing import Set

import numpy as np
import pandas as pd

import src.dashboard.tabs.model_performance as mp_tab


def _collect_local_stores(node: ast.AST) -> Set[str]:
    """Collect variable names bound inside a single function/comprehension scope."""
    bound: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            bound.add(sub.id)
        elif isinstance(sub, ast.arg):
            bound.add(sub.arg)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not node:
            bound.add(sub.name)
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(sub, ast.ImportFrom):
            for alias in sub.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            bound.add(sub.name)
    return bound


def test_dashboard_functions_have_zero_cross_scope_undefined_names() -> None:
    """Every function in src/dashboard/ must only reference names bound in its own scope, module scope, or builtins."""
    builtin_names = set(dir(builtins))
    dashboard_files = [
        Path("src/dashboard/app.py"),
        Path("src/dashboard/tabs/live_monitor.py"),
        Path("src/dashboard/tabs/forecasting.py"),
        Path("src/dashboard/tabs/audit_log.py"),
        Path("src/dashboard/tabs/model_performance.py"),
    ]
    violations = []
    for path in dashboard_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_bound: Set[str] = set(builtin_names) | {"__file__", "__name__", "__doc__", "__package__"}
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                module_bound.add(stmt.name)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    module_bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    if alias.name != "*":
                        module_bound.add(alias.asname or alias.name)
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        module_bound.add(sub.id)

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_bound = module_bound | _collect_local_stores(stmt)
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        if sub.id not in fn_bound:
                            violations.append(f"{path}:{stmt.name}:L{sub.lineno}:{sub.id}")

    assert violations == [], f"Cross-scope undefined names found in dashboard: {violations}"


def test_cached_feature_importances_returns_all_three_horizons() -> None:
    """_cached_feature_importances fits once and returns feature dicts for 1, 5, and 21 sessions."""
    rng = np.random.default_rng(58)
    n = 75
    dates = pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, size=n)))
    df = pd.DataFrame(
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
    mp_tab._cached_feature_importances.clear()
    res = mp_tab._cached_feature_importances("AAPL", "linear", n, dates[-1], df)
    assert set(res.keys()) == {"1_SESSION", "5_SESSIONS", "21_SESSIONS"}
    for h_key, coefs in res.items():
        assert len(coefs) > 0, f"Expected non-empty feature importances for {h_key}"
