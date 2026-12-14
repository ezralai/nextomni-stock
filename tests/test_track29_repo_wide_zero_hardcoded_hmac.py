"""Track 29 repo-wide Pillar 2 security gate: zero hardcoded HMAC keys across all of src/."""

import ast
import builtins
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"

HARDCODED_KEY_RE = re.compile(
    r"^[ \t]*(?:[A-Z0-9_]*(?:HMAC|SIGNING)_(?:KEY|SECRET)|_?DEFAULT_HMAC_(?:KEY|SECRET)|_HMAC_SECRET)"
    r"[ \t]*=[ \t]*b?[\"'][^\"'\n]+[\"']",
    re.MULTILINE,
)


def test_entire_src_tree_has_zero_hardcoded_hmac_keys_or_rogue_hmac_calls():
    rogue_hmac_calls: list[str] = []
    hardcoded_keys: list[str] = []

    for p in sorted(SRC_DIR.rglob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        txt = p.read_text(encoding="utf-8")
        if HARDCODED_KEY_RE.search(txt):
            hardcoded_keys.append(rel)
        if rel != "src/security/audit.py" and "hmac.new(" in txt:
            rogue_hmac_calls.append(rel)

    assert hardcoded_keys == [], f"Hardcoded HMAC/signing key literals found in src/: {hardcoded_keys}"
    assert rogue_hmac_calls == [], f"Direct hmac.new() calls outside src/security/audit.py: {rogue_hmac_calls}"


def test_all_analytics_modules_compile_with_zero_undefined_names():
    bi = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}
    offenders: dict[str, list[str]] = {}

    for p in sorted((SRC_DIR / "analytics").glob("*.py")):
        txt = p.read_text(encoding="utf-8")
        tree = ast.parse(txt)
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
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used.add(node.id)

        undef = sorted(used - defined)
        if undef:
            offenders[p.name] = undef

    assert offenders == {}, f"Undefined names in src/analytics/: {offenders}"
