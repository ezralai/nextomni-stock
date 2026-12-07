"""Regression tests for Track 13: Calibration Schema & Bounds Guards,
PersistenceBaselineModel Validation + Cached Calendar, and Purged Chronological Split.
"""

from pathlib import Path
import pandas as pd
import pytest

from src.analytics.calibration import evaluate_interval_calibration
from src.models.baseline import PersistenceBaselineModel
from src.models.splitter import chronological_train_test_split
from src.security.validators import SecurityValidationError


def test_evaluate_interval_calibration_guards_empty_schema_and_bounds() -> None:
    """Verify empty/missing-column DataFrames return INSUFFICIENT_DATA and invalid confidence raises."""
    r_empty = evaluate_interval_calibration(pd.DataFrame())
    assert r_empty.calibration_status == "INSUFFICIENT_DATA"
    assert r_empty.sample_size == 0

    r_missing = evaluate_interval_calibration(pd.DataFrame({"ticker": ["JPM"]}))
    assert r_missing.calibration_status == "INSUFFICIENT_DATA"

    with pytest.raises(ValueError, match="confidence_level"):
        evaluate_interval_calibration(pd.DataFrame(), confidence_level=1.0)
    with pytest.raises(ValueError, match="confidence_level"):
        evaluate_interval_calibration(pd.DataFrame(), confidence_level=0.0)

    # Legacy alias columns work seamlessly
    alias_df = pd.DataFrame(
        {
            "ticker": ["JPM"] * 6,
            "prediction_interval_lower": [95.0] * 6,
            "prediction_interval_upper": [105.0] * 6,
            "actual_target_price": [98.0, 100.0, 102.0, 101.0, 99.0, 108.0],
        }
    )
    r_alias = evaluate_interval_calibration(alias_df, confidence_level=0.80)
    assert r_alias.sample_size == 6
    assert r_alias.calibration_status == "WELL_CALIBRATED"


def test_persistence_baseline_validates_ticker_and_horizon(tmp_path: Path) -> None:
    """Verify PersistenceBaselineModel rejects invalid tickers and non-positive horizons."""
    model = PersistenceBaselineModel()
    with pytest.raises(SecurityValidationError):
        model.generate_future_forecast("BAD;TICKER", "XNYS", horizon_sessions=1, db_path=tmp_path / "x.db")
    with pytest.raises(ValueError, match="horizon_sessions"):
        model.generate_future_forecast("JPM", "XNYS", horizon_sessions=0, db_path=tmp_path / "x.db")


def test_chronological_train_test_split_enforces_purge_gap() -> None:
    """Verify purge_gap removes exact boundary rows between train and test partitions."""
    df = pd.DataFrame({"idx": list(range(50))})
    train_df, test_df = chronological_train_test_split(df, train_ratio=0.8, purge_gap=4)

    assert len(train_df) == 36  # 40 - 4
    assert len(test_df) == 10   # 50 - 40
    assert int(train_df["idx"].max()) == 35
    assert int(test_df["idx"].min()) == 40

    with pytest.raises(ValueError, match="purge_gap"):
        chronological_train_test_split(df, train_ratio=0.8, purge_gap=-1)
    with pytest.raises(ValueError, match="purge_gap"):
        chronological_train_test_split(df, train_ratio=0.2, purge_gap=15)
