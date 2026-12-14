"""Track 23 regression tests for dashboard tabs undefined-name safety and caching."""

import ast
import builtins
from pathlib import Path
import pytest

from src.dashboard.tabs import audit_log, forecasting, live_monitor, model_performance


TABS_DIR = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "tabs"


@pytest.mark.parametrize(
    "tab_file",
    ["live_monitor.py", "audit_log.py", "forecasting.py", "model_performance.py"],
)
def test_core_dashboard_tabs_have_zero_undefined_names(tab_file: str):
    path = TABS_DIR / tab_file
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

    undefined = sorted(used - defined)
    assert undefined == [], f"Undefined names in {tab_file}: {undefined}"


def test_dashboard_tabs_expose_cached_helpers_and_required_modules():
    assert hasattr(live_monitor, "np")
    assert hasattr(model_performance, "math")
    assert hasattr(audit_log._cached_system_health_audit, "clear")
    assert hasattr(model_performance._cached_walk_forward_summary, "clear")
    assert callable(forecasting.render_forecasting_tab)
