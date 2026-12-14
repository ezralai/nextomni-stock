"""Track 25 architectural hygiene gate: zero unused imports and zero undefined names in core packages."""

import ast
import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE_DIRS = [
    "src/data",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/security",
    "src/cli_commands",
]


def _iter_core_files(include_dashboard: bool = False) -> list[Path]:
    files = [ROOT / "src" / "config.py"]
    dirs = CORE_DIRS + (["src/dashboard"] if include_dashboard else [])
    for d in dirs:
        for p in sorted((ROOT / d).rglob("*.py")):
            if p.name != "__init__.py":
                files.append(p)
    return files


def test_core_packages_have_zero_unused_top_level_imports():
    offenders: dict[str, list[str]] = {}
    for p in _iter_core_files(include_dashboard=False):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                for tok in n.value.replace("[", " ").replace("]", " ").replace(",", " ").split():
                    used.add(tok)

        unused = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    if name not in used:
                        unused.append(name)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "__future__":
                    continue
                for alias in node.names:
                    name = alias.asname or alias.name
                    if name not in used:
                        unused.append(name)
        if unused:
            offenders[str(p.relative_to(ROOT))] = unused

    assert offenders == {}, f"Unused top-level imports in core packages: {offenders}"


def test_core_and_dashboard_packages_have_zero_undefined_names():
    bi = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
    offenders: dict[str, list[str]] = {}

    for p in _iter_core_files(include_dashboard=True):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        defined = set(bi)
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
                if hasattr(node, "args"):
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

        undef = sorted(used - defined)
        if undef:
            offenders[str(p.relative_to(ROOT))] = undef

    assert offenders == {}, f"Undefined names in core/dashboard packages: {offenders}"
