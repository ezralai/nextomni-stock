"""Track 100 Milestone: Permanent Repo-Wide Zero Weak Hash (MD5/SHA1) AST Gate."""

import ast
from pathlib import Path
from typing import List, Tuple

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"


def _find_weak_hash_calls(src_root: Path) -> List[Tuple[str, int, str]]:
    """Return (rel_path, lineno, kind) for any md5/sha1 call in src/."""
    hits: List[Tuple[str, int, str]] = []
    for py_path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            rel = py_path.relative_to(src_root.parent).as_posix()
            if isinstance(fn, ast.Attribute) and fn.attr in ("md5", "sha1"):
                hits.append((rel, node.lineno, fn.attr))
            elif isinstance(fn, ast.Name) and fn.id in ("md5", "sha1"):
                hits.append((rel, node.lineno, fn.id))
            elif isinstance(fn, ast.Attribute) and fn.attr == "new" and node.args:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and arg0.value.lower() in ("md5", "sha1")
                ):
                    hits.append((rel, node.lineno, f"new({arg0.value})"))
    return hits


def test_entire_src_tree_has_zero_weak_md5_or_sha1_hash_calls() -> None:
    """Permanent AST gate: enforce 0 md5/sha1 calls across src/ (use sha256+)."""
    hits = _find_weak_hash_calls(SRC_ROOT)
    assert hits == [], f"Found weak hash calls in src/: {hits}"
