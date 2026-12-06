"""Regression tests for Track 12: Causal IC Drift Monitoring (zero warm-up lookahead &
empty-schema guard) and 100% try/finally SQLite connection cleanup in src/data/db.py.
"""

import ast
from pathlib import Path
import numpy as np
import pandas as pd

from src.analytics.drift import calculate_information_coefficient_drift


def test_ic_drift_handles_empty_and_missing_column_dataframes() -> None:
    """Verify empty or schema-incomplete DataFrames return INSUFFICIENT_DATA without KeyError."""
    r_empty = calculate_information_coefficient_drift(pd.DataFrame())
    assert r_empty.decay_status == "INSUFFICIENT_DATA"
    assert r_empty.sample_size == 0

    r_missing = calculate_information_coefficient_drift(pd.DataFrame({"ticker": ["JPM"]}))
    assert r_missing.decay_status == "INSUFFICIENT_DATA"
    assert r_missing.sample_size == 0


def test_ic_drift_rolling_curve_is_strictly_causal() -> None:
    """Altering future rows (>= 10) must not change rolling_ic or rolling_rank_ic for indices < 10."""
    rng = np.random.default_rng(7)
    n = 25
    dates = pd.date_range("2025-01-01", periods=n, freq="B").strftime("%Y-%m-%d")
    origin = np.full(n, 100.0)
    pred_ret = rng.normal(0.005, 0.02, size=n)
    real_ret = 0.6 * pred_ret + rng.normal(0.0, 0.01, size=n)

    df_base = pd.DataFrame(
        {
            "ticker": ["JPM"] * n,
            "horizon_type": ["1_SESSION"] * n,
            "target_session_date": dates,
            "origin_price": origin,
            "predicted_price": origin * (1.0 + pred_ret),
            "actual_price": origin * (1.0 + real_ret),
        }
    )

    df_future_mutated = df_base.copy()
    # Invert realized returns strictly for future indices >= 10
    df_future_mutated.loc[10:, "actual_price"] = origin[10:] * (1.0 - 2.0 * pred_ret[10:])

    rec_base = calculate_information_coefficient_drift(df_base, window=10)
    rec_mut = calculate_information_coefficient_drift(df_future_mutated, window=10)

    # First 10 rolling points (including warm-up prefix 0..3!) must be bit-identical
    np.testing.assert_allclose(
        rec_base.history_df.iloc[:10]["rolling_ic"].to_numpy(),
        rec_mut.history_df.iloc[:10]["rolling_ic"].to_numpy(),
        atol=0.0,
    )
    np.testing.assert_allclose(
        rec_base.history_df.iloc[:10]["rolling_rank_ic"].to_numpy(),
        rec_mut.history_df.iloc[:10]["rolling_rank_ic"].to_numpy(),
        atol=0.0,
    )


def test_db_module_closes_all_connections_in_try_finally() -> None:
    """AST audit confirming 100% of src/data/db.py functions using get_connection have try/finally."""
    db_path = Path(__file__).resolve().parent.parent / "src" / "data" / "db.py"
    tree = ast.parse(db_path.read_text(encoding="utf-8"))

    missing = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != "get_connection":
            src = ast.unparse(node)
            if "get_connection" in src:
                has_finally = any(isinstance(n, ast.Try) and n.finalbody for n in ast.walk(node))
                if not has_finally:
                    missing.append(node.name)

    assert missing == [], f"Functions in src/data/db.py missing try/finally conn.close(): {missing}"
