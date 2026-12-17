"""Track 57 regression tests: Streamlit dashboard page_config order, monitor singleton, and error boundaries."""

import ast
from pathlib import Path
from unittest.mock import MagicMock

import src.dashboard.app as dash_app


def test_set_page_config_is_first_statement_in_render_dashboard() -> None:
    """st.set_page_config must be the very first statement in render_dashboard before any cached st.* call."""
    app_path = Path("src/dashboard/app.py")
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    render_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "render_dashboard"
    )
    # Skip docstring
    stmts = [
        s for s in render_fn.body
        if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
    ]
    first_call = stmts[0]
    assert isinstance(first_call, ast.Expr) and isinstance(first_call.value, ast.Call)
    assert isinstance(first_call.value.func, ast.Attribute)
    assert first_call.value.func.attr == "set_page_config"


def test_load_market_quotes_force_refresh_bypasses_streamlit_cache(monkeypatch) -> None:
    """force_refresh=True must clear cache and fetch fresh quotes via the shared monitor service."""
    fake_service = MagicMock()
    fake_service.get_multi_quotes.side_effect = [["q1"], ["q2"], ["q3"]]
    monkeypatch.setattr(dash_app, "_get_monitor_service", lambda: fake_service)
    dash_app._load_cached_market_quotes.clear()

    first = dash_app.load_market_quotes(force_refresh=False)
    second = dash_app.load_market_quotes(force_refresh=False)
    assert first == ["q1"]
    assert second == ["q1"]  # Served from Streamlit cache
    assert fake_service.get_multi_quotes.call_count == 1

    refreshed_1 = dash_app.load_market_quotes(force_refresh=True)
    refreshed_2 = dash_app.load_market_quotes(force_refresh=True)
    assert refreshed_1 == ["q2"]
    assert refreshed_2 == ["q3"]  # Each force_refresh hits the service instead of returning stale cached True
    assert fake_service.get_multi_quotes.call_count == 3
