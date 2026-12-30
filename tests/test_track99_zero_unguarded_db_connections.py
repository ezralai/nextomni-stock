"""Track 99: Permanent Repo-Wide Zero Unguarded get_connection() AST Gate."""

import ast
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import pytest

from src.analytics.accrual_anomaly import evaluate_accrual_anomaly_profile
import src.data.db as db

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"


def _find_unguarded_get_connection_calls(src_root: Path) -> List[Tuple[str, int, str]]:
    """Return (rel_path, lineno, func_name) for any get_connection() call without closing() or immediate try/finally."""
    leaks: List[Tuple[str, int, str]] = []
    for py_path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            parents = {
                child: parent
                for parent in ast.walk(func)
                for child in ast.iter_child_nodes(parent)
            }
            for node in ast.walk(func):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if name != "get_connection":
                    continue

                # Case 1: wrapped directly in closing(get_connection(...))
                par = parents.get(node)
                if isinstance(par, ast.Call) and (
                    (isinstance(par.func, ast.Name) and par.func.id == "closing")
                    or (isinstance(par.func, ast.Attribute) and par.func.attr == "closing")
                ):
                    continue

                # Case 2: conn = get_connection(...) immediately followed by try: ... finally: conn.close()
                safe = False
                if (
                    isinstance(par, ast.Assign)
                    and len(par.targets) == 1
                    and isinstance(par.targets[0], ast.Name)
                ):
                    var = par.targets[0].id
                    block_parent = parents.get(par)
                    body = getattr(block_parent, "body", [])
                    if par in body:
                        idx = body.index(par)
                        if idx + 1 < len(body) and isinstance(body[idx + 1], ast.Try):
                            fin = body[idx + 1].finalbody
                            for stmt in ast.walk(ast.Module(body=fin, type_ignores=[])):
                                if (
                                    isinstance(stmt, ast.Call)
                                    and isinstance(stmt.func, ast.Attribute)
                                    and stmt.func.attr == "close"
                                    and isinstance(stmt.func.value, ast.Name)
                                    and stmt.func.value.id == var
                                ):
                                    safe = True
                                    break
                if not safe:
                    rel = py_path.relative_to(src_root.parent).as_posix()
                    leaks.append((rel, node.lineno, func.name))
    return leaks


def test_entire_src_tree_has_zero_unguarded_get_connection_calls() -> None:
    """Permanent AST gate: every get_connection() in src/ must be closed via closing() or immediate try/finally."""
    leaks = _find_unguarded_get_connection_calls(SRC_ROOT)
    assert leaks == [], f"Found unguarded get_connection() leaks: {leaks}"


def test_backup_database_closes_source_connection_when_dest_connect_fails(tmp_path: Path) -> None:
    """If sqlite3.connect(dest) raises during backup_database(), src_conn must still be closed."""
    src_db = tmp_path / "source.db"
    db.init_db(src_db)
    dst_db = tmp_path / "backup.db"

    mock_src = MagicMock()
    with patch("src.data.db.get_connection", return_value=mock_src) as mock_get, patch(
        "src.data.db.sqlite3.connect", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            db.backup_database(db_path=src_db, destination_path=dst_db, base_dir=tmp_path)

    assert mock_get.call_count >= 1
    assert mock_src.close.call_count == mock_get.call_count


def test_analytics_closing_guard_closes_connection_on_query_error() -> None:
    """Wrapped analytics queries must deterministically close SQLite connections on exception."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.execute.side_effect = RuntimeError("missing table")
    mock_conn.cursor.return_value = mock_cursor

    with patch("src.data.db.get_connection", return_value=mock_conn):
        receipt = evaluate_accrual_anomaly_profile("AAPL")

    mock_conn.close.assert_called_once()
    assert receipt.ticker == "AAPL"
    assert receipt.verify_integrity() is True
