"""Track 28 security AST gate and MultiHorizonForecaster input validation regression tests."""

import ast
from pathlib import Path
import pandas as pd
import pytest

from src.models.multi_horizon import MultiHorizonForecaster
from src.security.validators import SecurityValidationError

ROOT = Path(__file__).resolve().parent.parent
CORE_DIRS = [
    "src/data",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/security",
    "src/cli_commands",
    "src/dashboard",
]


def test_core_packages_have_zero_dynamic_sql_cold_calendars_or_unsafe_calls():
    files = [ROOT / "src" / "config.py"]
    for d in CORE_DIRS:
        files.extend(sorted((ROOT / d).rglob("*.py")))

    sql_concat: list[str] = []
    cold_calendars: list[str] = []
    unsafe_calls: list[str] = []

    for p in files:
        txt = p.read_text(encoding="utf-8")
        if "get_calendar(" in txt and p.name != "session_status.py":
            for lineno, line in enumerate(txt.splitlines(), 1):
                if "get_calendar(" in line and "get_exchange_calendar" not in line:
                    cold_calendars.append(f"{p.relative_to(ROOT)}:{lineno}")

        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in ("execute", "executemany", "executescript"):
                    if node.args and isinstance(node.args[0], (ast.JoinedStr, ast.BinOp)):
                        sql_concat.append(f"{p.relative_to(ROOT)}:{node.lineno}")
                if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                    unsafe_calls.append(f"{p.relative_to(ROOT)}:{node.lineno}:{fn.id}")
                if (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "load"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "pickle"
                ):
                    unsafe_calls.append(f"{p.relative_to(ROOT)}:{node.lineno}:pickle.load")

    assert sql_concat == [], f"Dynamic SQL string interpolation detected: {sql_concat}"
    assert cold_calendars == [], f"Uncached get_calendar() detected outside session_status.py: {cold_calendars}"
    assert unsafe_calls == [], f"Unsafe eval/exec/pickle.load calls detected: {unsafe_calls}"


def test_multi_horizon_predict_all_horizons_validates_inputs():
    forecaster = MultiHorizonForecaster(model_family="linear")
    forecaster.is_fitted = True

    empty_df = pd.DataFrame(columns=["session_date", "open", "high", "low", "close", "adj_close", "volume"])

    with pytest.raises(SecurityValidationError):
        forecaster.predict_all_horizons(empty_df, ticker="../EVIL", exchange="XNYS")

    for bad_conf in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="confidence_level"):
            forecaster.predict_all_horizons(empty_df, ticker="JPM", exchange="XNYS", confidence_level=bad_conf)

    with pytest.raises(ValueError, match="at least 25 sessions|empty"):
        forecaster.predict_all_horizons(empty_df, ticker="JPM", exchange="XNYS", confidence_level=0.80)
