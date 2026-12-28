"""Chronological data splitting and target alignment for time-series forecasting.

Strictly preserves temporal ordering to prevent lookahead bias.
"""

import math
from numbers import Integral
from typing import Tuple
import pandas as pd

from src.config import PRICE_COLUMN


def align_forecasting_target(
    df: pd.DataFrame,
    horizon_sessions: int = 1,
    price_col: str = PRICE_COLUMN,
) -> pd.DataFrame:
    """Align features at session t with target price at session t + k.

    Target Definition:
        For horizon k, target_price = P_{t+k}.
        target_session_date = session_date_{t+k}.

    Args:
        df: Chronologically sorted observations DataFrame.
        horizon_sessions: Number of future trading sessions (1, 5, 21).
        price_col: Column name of price to forecast (default: adj_close).

    Returns:
        pd.DataFrame: Contains original columns plus 'target_price' and 'target_session_date'.
        Note: The last `horizon_sessions` rows will have NaN for target_price because
        their future target sessions have not yet occurred.
    """
    if isinstance(horizon_sessions, bool) or not isinstance(horizon_sessions, Integral) or int(horizon_sessions) < 1:
        raise ValueError(f"horizon_sessions must be >= 1 (integer), got {horizon_sessions}.")
    horizon_sessions = int(horizon_sessions)
    if "session_date" not in df.columns or price_col not in df.columns:
        raise ValueError(f"DataFrame must contain 'session_date' and '{price_col}' columns.")
    if df.empty or len(df) <= horizon_sessions:
        raise ValueError(
            f"DataFrame has {len(df)} rows, which is insufficient for horizon {horizon_sessions}."
        )

    aligned = df.copy()
    aligned = aligned.sort_values("session_date", ascending=True).reset_index(drop=True)

    # Shift backwards by horizon_sessions: row t receives value from row t + horizon_sessions
    aligned["target_price"] = aligned[price_col].shift(-horizon_sessions)
    aligned["target_session_date"] = aligned["session_date"].shift(-horizon_sessions)

    return aligned


def chronological_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    purge_gap: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically into train and test sets with optional boundary purging.

    NEVER randomly shuffles rows. When purge_gap > 0 (e.g., h - 1 for multi-horizon targets),
    drops `purge_gap` boundary rows from the end of the training partition so no training
    target overlaps the test partition.

    Args:
        df: Chronologically sorted DataFrame.
        train_ratio: Fraction of historical observations allocated to training (e.g. 0.8).
        purge_gap: Number of boundary rows to purge between train and test (default: 0).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    if isinstance(train_ratio, bool) or not math.isfinite(train_ratio) or not (0.1 <= train_ratio <= 0.9):
        raise ValueError(f"train_ratio must be between 0.1 and 0.9, got {train_ratio}.")
    if isinstance(purge_gap, bool) or not isinstance(purge_gap, Integral) or int(purge_gap) < 0:
        raise ValueError(f"purge_gap must be an integer >= 0, got {purge_gap}.")
    purge_gap = int(purge_gap)

    if len(df) < 5:
        raise ValueError("DataFrame too small to split chronologically.")

    ordered = (
        df.sort_values("session_date", ascending=True).reset_index(drop=True)
        if "session_date" in df.columns
        else df.reset_index(drop=True)
    )

    split_idx = int(len(ordered) * train_ratio)
    train_end = split_idx - purge_gap
    if train_end < 1:
        raise ValueError(
            f"purge_gap ({purge_gap}) leaves no training rows for split_idx ({split_idx})."
        )

    train_df = ordered.iloc[:train_end].copy().reset_index(drop=True)
    test_df = ordered.iloc[split_idx:].copy().reset_index(drop=True)

    return train_df, test_df
