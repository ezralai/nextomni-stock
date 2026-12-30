"""Track 87 regression tests & permanent repo-wide AST API-contract signature gate."""

import ast
import inspect
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from src.analytics.fama_macbeth import evaluate_fama_macbeth_profile
from src.analytics.portfolio import build_aligned_returns_matrix
from src.analytics.rmt_denoiser import denoise_covariance_matrix
from src.data.db import get_all_stocks, get_observations, get_predictions


def test_repo_wide_core_api_callers_match_canonical_function_signatures():
    """Permanent AST gate: every call in src/ to key cross-module APIs must use valid kwargs."""
    registry = {
        "build_aligned_returns_matrix": set(inspect.signature(build_aligned_returns_matrix).parameters.keys()),
        "denoise_covariance_matrix": set(inspect.signature(denoise_covariance_matrix).parameters.keys()),
        "get_observations": set(inspect.signature(get_observations).parameters.keys()),
        "get_predictions": set(inspect.signature(get_predictions).parameters.keys()),
        "get_all_stocks": set(inspect.signature(get_all_stocks).parameters.keys()),
    }

    src_root = Path(__file__).resolve().parents[1] / "src"
    violations = []

    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            if func_name not in registry:
                continue

            allowed_kwargs = registry[func_name]
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in allowed_kwargs:
                    rel = py_file.relative_to(src_root.parent)
                    violations.append(
                        f"{rel}:{node.lineno} calls {func_name}(..., {kw.arg}=...) "
                        f"not in {sorted(allowed_kwargs)}"
                    )

    assert not violations, "Invalid keyword arguments detected in src/:\n" + "\n".join(violations)


def test_fama_macbeth_uses_canonical_build_aligned_returns_matrix_signature(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track87-test-secret-key-0123456789")
    rng = np.random.default_rng(87)
    dates = pd.date_range("2025-01-02", periods=90, freq="B")
    df = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0005, 0.015, 90),
            "MSFT": rng.normal(0.0004, 0.014, 90),
            "GOOG": rng.normal(0.0003, 0.016, 90),
            "AMZN": rng.normal(0.0006, 0.017, 90),
            "SPY": rng.normal(0.0004, 0.010, 90),
        },
        index=dates,
    )

    with patch("src.analytics.fama_macbeth.build_aligned_returns_matrix", return_value=df) as mock_build:
        rec = evaluate_fama_macbeth_profile(
            universe=["AAPL", "MSFT", "GOOG", "AMZN"],
            benchmark_ticker="SPY",
            lookback_window=60,
        )
        _, kwargs = mock_build.call_args
        assert "min_sessions" in kwargs
        assert "lookback_window" not in kwargs

    assert rec.sample_sessions == 60
    assert rec.verify_integrity() is True

    with pytest.raises(ValueError, match="lookback_window"):
        evaluate_fama_macbeth_profile(["AAPL", "MSFT", "GOOG", "AMZN"], lookback_window=30.5)  # type: ignore[arg-type]
