"""Track 24 regression tests for analytics_eda and forecasting dashboard tabs."""

import ast
import builtins
from pathlib import Path

from src.dashboard.tabs import analytics_eda, forecasting


TABS_DIR = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "tabs"


def _find_undefined_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    defined = set(dir(builtins))
    used = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            for arg in (
                node.args.posonlyargs
                + node.args.args
                + node.args.kwonlyargs
            ):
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
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)

    return sorted(used - defined)


def test_analytics_eda_tab_has_zero_undefined_names():
    undef = _find_undefined_names(TABS_DIR / "analytics_eda.py")
    assert undef == [], f"Undefined names in analytics_eda.py: {undef}"
    assert hasattr(analytics_eda, "math")


def test_forecasting_tab_exposes_cached_forecasts_helper():
    undef = _find_undefined_names(TABS_DIR / "forecasting.py")
    assert undef == [], f"Undefined names in forecasting.py: {undef}"
    assert hasattr(forecasting._cached_multi_horizon_forecasts, "clear")
