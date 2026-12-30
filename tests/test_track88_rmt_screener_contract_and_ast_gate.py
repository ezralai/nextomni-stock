"""Track 88 regression tests for RMT screener API contract fix and expanded repo-wide AST signature gate."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.analytics.eda import compute_stock_analytics
from src.analytics.portfolio import (
    build_aligned_returns_matrix,
    compute_ledoit_wolf_covariance,
)
from src.analytics.regime import detect_market_regime
from src.analytics.rmt_denoiser import (
    denoise_covariance_matrix,
    evaluate_rmt_denoising_profile,
)
from src.analytics.screener import screen_asset_universe
from src.data.db import (
    get_all_stocks,
    get_observations,
    get_predictions,
    save_observations,
    save_prediction,
    save_prediction_evaluation,
)
from src.features.builder import build_feature_matrix
from src.models.splitter import align_forecasting_target, chronological_train_test_split
from src.security.audit import compute_receipt_hmac
from src.security.validators import (
    assert_finite_number,
    validate_exchange,
    validate_session_date,
    validate_ticker,
)


def test_expanded_repo_wide_core_api_callers_match_canonical_signatures():
    """Permanent AST gate: every call in src/ to 20 core cross-module APIs must pass only valid kwargs."""
    core_funcs = [
        build_aligned_returns_matrix,
        denoise_covariance_matrix,
        get_observations,
        get_predictions,
        get_all_stocks,
        screen_asset_universe,
        compute_stock_analytics,
        detect_market_regime,
        build_feature_matrix,
        align_forecasting_target,
        chronological_train_test_split,
        compute_ledoit_wolf_covariance,
        compute_receipt_hmac,
        validate_ticker,
        validate_exchange,
        validate_session_date,
        assert_finite_number,
        save_observations,
        save_prediction,
        save_prediction_evaluation,
    ]
    registry = {f.__name__: set(inspect.signature(f).parameters.keys()) for f in core_funcs}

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


def test_rmt_denoiser_auto_select_calls_screen_asset_universe_with_min_observations(monkeypatch):
    monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "track88-test-secret-key-0123456789")
    rng = np.random.default_rng(88)
    dates = pd.date_range("2025-01-02", periods=80, freq="B")
    mock_returns = pd.DataFrame(
        {
            "AAPL": rng.normal(0.0005, 0.015, 80),
            "MSFT": rng.normal(0.0004, 0.014, 80),
            "NVDA": rng.normal(0.0006, 0.022, 80),
        },
        index=dates,
    )
    fake_records = [SimpleNamespace(ticker="AAPL"), SimpleNamespace(ticker="MSFT"), SimpleNamespace(ticker="NVDA")]

    with (
        patch("src.analytics.rmt_denoiser.screen_asset_universe", return_value=fake_records) as mock_screen,
        patch("src.analytics.rmt_denoiser.build_aligned_returns_matrix", return_value=mock_returns),
    ):
        receipt, _, _ = evaluate_rmt_denoising_profile(
            tickers=None, exchange="XNYS", lookback_sessions=60
        )
        _, kwargs = mock_screen.call_args
        assert kwargs.get("min_observations") == 60
        assert "min_sessions" not in kwargs

    assert receipt.num_assets == 3
    assert receipt.verify_integrity() is True
