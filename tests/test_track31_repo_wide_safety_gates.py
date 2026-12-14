"""Track 31 repo-wide AST safety gates: zero dynamic SQL, zero unsafe calls, and safe relative db_path."""

import ast
from pathlib import Path
import numpy as np

from src.analytics.aitsahalia_jacod_jumps import (
    evaluate_aitsahalia_from_prices,
    persist_as_record,
)

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"


def test_entire_src_tree_has_zero_dynamic_sql_unsafe_calls_or_bare_dirname_makedirs():
    sql_concat: list[str] = []
    unsafe_calls: list[str] = []
    makedirs_bugs: list[str] = []

    for p in sorted(SRC_DIR.rglob("*.py")):
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        txt = p.read_text(encoding="utf-8")
        if "os.makedirs(os.path.dirname(" in txt:
            for lineno, line in enumerate(txt.splitlines(), 1):
                if "os.makedirs(os.path.dirname(" in line and "abspath" not in line:
                    makedirs_bugs.append(f"{rel}:{lineno}")

        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in ("execute", "executemany", "executescript"):
                    if node.args and isinstance(node.args[0], (ast.JoinedStr, ast.BinOp)):
                        sql_concat.append(f"{rel}:{node.lineno}")
                if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                    unsafe_calls.append(f"{rel}:{node.lineno}:{fn.id}")
                if (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "load"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "pickle"
                ):
                    unsafe_calls.append(f"{rel}:{node.lineno}:pickle.load")

    assert sql_concat == [], f"Dynamic SQL string interpolation in src/: {sql_concat}"
    assert unsafe_calls == [], f"Unsafe eval/exec/pickle.load calls in src/: {unsafe_calls}"
    assert makedirs_bugs == [], f"Bare os.makedirs(os.path.dirname(...)) without abspath: {makedirs_bugs}"


def test_relative_filename_db_path_persists_without_makedirs_error(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(123)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 120)))
    receipt = evaluate_aitsahalia_from_prices(prices, ticker="AAPL")

    # Bare relative filename previously crashed os.makedirs("", exist_ok=True)
    persist_as_record(receipt, db_path="rel_jumps.db")
    assert (tmp_path / "rel_jumps.db").is_file()
