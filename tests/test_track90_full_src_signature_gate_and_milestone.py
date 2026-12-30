"""Track 90 Milestone: Permanent full-src cross-module AST keyword-argument signature gate."""

import ast
import importlib
import inspect
from pathlib import Path
from typing import Dict, List, Tuple


def test_entire_src_tree_cross_module_calls_match_canonical_signatures():
    """Permanent AST gate: every imported src.* direct and module-qualified call in src/ must pass valid kwargs."""
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    mod_cache: Dict[str, object] = {}
    violations: List[str] = []

    def _get_module(mod_name: str):
        if mod_name not in mod_cache:
            mod_cache[mod_name] = importlib.import_module(mod_name)
        return mod_cache[mod_name]

    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        direct_imports: Dict[str, Tuple[str, str]] = {}
        module_aliases: Dict[str, str] = {}

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                for alias in node.names:
                    direct_imports[alias.asname or alias.name] = (node.module, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src."):
                        module_aliases[alias.asname or alias.name] = alias.name

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue

            mod_name = None
            attr = None
            if isinstance(node.func, ast.Name) and node.func.id in direct_imports:
                mod_name, attr = direct_imports[node.func.id]
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in module_aliases
            ):
                mod_name = module_aliases[node.func.value.id]
                attr = node.func.attr

            if not mod_name or not attr:
                continue

            mod_obj = _get_module(mod_name)
            target = getattr(mod_obj, attr, None)
            if target is None or not callable(target):
                continue

            try:
                sig = inspect.signature(target)
            except (TypeError, ValueError):
                continue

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

    assert not violations, "Cross-module keyword-argument contract violations in src/:\n" + "\n".join(violations)
