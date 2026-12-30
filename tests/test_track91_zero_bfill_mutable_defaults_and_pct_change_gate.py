"""Track 91 permanent repo-wide AST hygiene & zero-leakage gates.

Enforces across the entire src/ tree:
1. Zero backward-fill lookahead calls (.bfill(), .backfill(), .fillna(method='bfill'|'backfill')).
2. Zero mutable default arguments ([], {}, set()) in function signatures.
3. Zero bare except: clauses (which swallow KeyboardInterrupt / SystemExit).
4. Zero unguarded .pct_change() calls without explicit fill_method=None in core & dashboard packages.
"""

import ast
from pathlib import Path


def test_entire_src_tree_has_zero_bfill_mutable_defaults_or_bare_excepts():
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    bfill_hits = []
    mutable_default_hits = []
    bare_except_hits = []

    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None
                ]
                for default in defaults:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        mutable_default_hits.append(
                            f"{rel}:{node.lineno} {node.name} has mutable default {type(default).__name__}"
                        )
            elif isinstance(node, ast.ExceptHandler) and node.type is None:
                bare_except_hits.append(f"{rel}:{node.lineno} bare except:")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("bfill", "backfill"):
                    bfill_hits.append(f"{rel}:{node.lineno} .{node.func.attr}()")
                elif node.func.attr == "fillna":
                    for kw in node.keywords:
                        if (
                            kw.arg == "method"
                            and isinstance(kw.value, ast.Constant)
                            and str(kw.value.value) in ("bfill", "backfill")
                        ):
                            bfill_hits.append(
                                f"{rel}:{node.lineno} .fillna(method={kw.value.value!r})"
                            )

    assert not bfill_hits, "Backward-fill lookahead calls found:\n" + "\n".join(bfill_hits)
    assert not mutable_default_hits, "Mutable default arguments found:\n" + "\n".join(mutable_default_hits)
    assert not bare_except_hits, "Bare except clauses found:\n" + "\n".join(bare_except_hits)


def test_core_and_dashboard_packages_pass_explicit_fill_method_to_pct_change():
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    hits = []
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        # Check all core, CLI, and dashboard packages (everything outside bulk academic analytics)
        if rel.parts[:2] == ("src", "analytics"):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "pct_change"
            ):
                if not any(kw.arg == "fill_method" for kw in node.keywords):
                    hits.append(f"{rel}:{node.lineno} .pct_change() missing fill_method=None")

    assert not hits, "Unguarded .pct_change() calls in core/dashboard packages:\n" + "\n".join(hits)
