"""Track 30 repo-wide AST gate: zero unclosed `with sqlite3.connect(...)` connection leaks in src/."""

import ast
from contextlib import closing
from pathlib import Path
import sqlite3
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"


def _is_direct_sqlite_connect(expr: ast.AST) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    fn = expr.func
    return (
        isinstance(fn, ast.Attribute)
        and fn.attr == "connect"
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "sqlite3"
    )


def test_entire_src_tree_has_zero_bare_with_sqlite_connect_leaks():
    leaks: list[str] = []
    for p in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if _is_direct_sqlite_connect(item.context_expr):
                        rel = str(p.relative_to(ROOT)).replace("\\", "/")
                        leaks.append(f"{rel}:{node.lineno}")

    assert leaks == [], (
        f"Unclosed `with sqlite3.connect(...)` leaks detected (must wrap in `contextlib.closing`): {leaks}"
    )


def test_closing_sqlite_context_commits_and_closes_deterministically(tmp_path: Path):
    db_file = tmp_path / "closing_verify.db"
    with closing(sqlite3.connect(db_file)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT);")
        conn.execute("INSERT INTO t (val) VALUES (?);", ("ok",))

    # Connection must be closed deterministically after exiting context
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        conn.execute("SELECT 1;")

    # Data must have been committed before close
    with closing(sqlite3.connect(db_file)) as verify_conn:
        row = verify_conn.execute("SELECT val FROM t;").fetchone()
        assert row == ("ok",)

    # File handle must be released cleanly on Windows
    db_file.unlink()
    assert not db_file.exists()
