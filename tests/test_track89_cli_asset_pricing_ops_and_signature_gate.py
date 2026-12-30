"""Track 89 regression tests for asset_pricing_ops CLI extraction & CLI/Dashboard cross-module AST signature gate."""

import ast
import importlib
import inspect
from pathlib import Path

import src.cli as cli_mod
import src.cli_commands.asset_pricing_ops as asset_pricing_ops


def test_cli_reexports_all_ten_asset_pricing_commands():
    expected = [
        "optimal_execution_command",
        "fama_french_command",
        "black_litterman_command",
        "idiosyncratic_vol_command",
        "liquidity_beta_command",
        "fama_macbeth_command",
        "higher_moments_command",
        "merton_credit_command",
        "hasbrouck_var_command",
        "vrp_command",
    ]
    for name in expected:
        assert getattr(cli_mod, name) is getattr(asset_pricing_ops, name)


def test_cli_and_dashboard_cross_module_calls_match_target_signatures():
    """Permanent AST gate: every imported src.* function call in CLI & dashboard must pass valid kwargs."""
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        [repo_root / "src" / "cli.py"]
        + sorted((repo_root / "src" / "cli_commands").glob("*.py"))
        + sorted((repo_root / "src" / "dashboard").rglob("*.py"))
    )

    mod_cache = {}
    violations = []

    for py_file in targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imports = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                for alias in node.names:
                    imports[alias.asname or alias.name] = (node.module, alias.name)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imports:
                mod_name, attr = imports[node.func.id]
                if mod_name not in mod_cache:
                    mod_cache[mod_name] = importlib.import_module(mod_name)
                obj = getattr(mod_cache[mod_name], attr, None)
                if obj is None or not callable(obj):
                    continue
                sig = inspect.signature(obj)
                if any(pr.kind == inspect.Parameter.VAR_KEYWORD for pr in sig.parameters.values()):
                    continue
                allowed = set(sig.parameters.keys())
                for kw in node.keywords:
                    if kw.arg is not None and kw.arg not in allowed:
                        rel = py_file.relative_to(repo_root)
                        violations.append(
                            f"{rel}:{node.lineno} calls {mod_name}.{attr}(..., {kw.arg}=...) "
                            f"not in {sorted(allowed)}"
                        )

    assert not violations, "Invalid CLI/Dashboard cross-module kwargs:\n" + "\n".join(violations)
