"""Track 59 regression tests: Closure-aware core AST scope gate & live_monitor cache isolation."""

import ast
import builtins
from pathlib import Path
from typing import List, Set


def _collect_direct_bindings(body: List[ast.stmt]) -> Set[str]:
    """Collect names bound in the given statement block without descending into nested functions/classes."""
    bound: Set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in body:
        _visit(stmt)
    return bound


def _check_function_scope(
    fn_node: ast.AST,
    enclosing_bound: Set[str],
    path: Path,
    violations: List[str],
) -> None:
    """Recursively verify every Name(Load) inside fn_node is bound in local, enclosing, module, or builtins."""
    assert isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef))
    args = fn_node.args
    arg_names = {
        a.arg
        for a in (
            list(args.posonlyargs)
            + list(args.args)
            + list(args.kwonlyargs)
            + ([args.vararg] if args.vararg else [])
            + ([args.kwarg] if args.kwarg else [])
        )
    }
    local_bound = enclosing_bound | arg_names | _collect_direct_bindings(fn_node.body)

    def _scan_exprs(node: ast.AST, scope: Set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_function_scope(node, scope, path, violations)
            return
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _check_function_scope(item, scope, path, violations)
            return
        if isinstance(node, ast.Lambda):
            l_args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            if node.args.vararg:
                l_args.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_args.add(node.args.kwarg.arg)
            _scan_exprs(node.body, scope | l_args)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_scope = set(scope)
            for gen in node.generators:
                _scan_exprs(gen.iter, comp_scope)
                for sub in ast.walk(gen.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        comp_scope.add(sub.id)
                for cond in gen.ifs:
                    _scan_exprs(cond, comp_scope)
            if isinstance(node, ast.DictComp):
                _scan_exprs(node.key, comp_scope)
                _scan_exprs(node.value, comp_scope)
            else:
                _scan_exprs(node.elt, comp_scope)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in scope:
                violations.append(f"{path}:{fn_node.name}:L{node.lineno}:{node.id}")
            return
        for child in ast.iter_child_nodes(node):
            _scan_exprs(child, scope)

    for stmt in fn_node.body:
        _scan_exprs(stmt, local_bound)


def test_all_core_packages_have_zero_closure_aware_undefined_names() -> None:
    """Every function, method, and closure across all core packages must have zero undefined names."""
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
    roots = [
        Path("src/config.py"),
        Path("src/data"),
        Path("src/features"),
        Path("src/models"),
        Path("src/evaluation"),
        Path("src/security"),
        Path("src/cli_commands"),
    ]
    files: List[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        else:
            files.extend(sorted(root.rglob("*.py")))

    violations: List[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        module_bound = builtin_names | _collect_direct_bindings(tree.body)
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_function_scope(stmt, module_bound, path, violations)
            elif isinstance(stmt, ast.ClassDef):
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _check_function_scope(item, module_bound, path, violations)

    assert violations == [], f"Undefined names detected across core packages: {violations}"


def test_live_monitor_force_refresh_does_not_nuke_global_streamlit_cache() -> None:
    """live_monitor.py must not call st.cache_data.clear() on Force Refresh (preserves model/CPCV caches)."""
    src_text = Path("src/dashboard/tabs/live_monitor.py").read_text(encoding="utf-8")
    assert "st.cache_data.clear()" not in src_text
