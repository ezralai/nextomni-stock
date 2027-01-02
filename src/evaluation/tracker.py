"""Prediction Tracking & Idempotent Evaluation Workflow for NextOmni Stock.

Implements immutable prediction recording, lifecycle state transitions
(PENDING -> AWAITING_ACTUAL -> EVALUATED / FAILED), and reconciled scoring.
"""

from datetime import datetime
import math
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import uuid
import numpy as np
import pandas as pd

from src.config import (
    DATABASE_PATH,
    PRICE_COLUMN,
    STATUS_AWAITING_ACTUAL,
    STATUS_FAILED,
    STATUS_PENDING,
    SUPPORTED_EXCHANGES,
)
from src.data.base_provider import BaseMarketDataProvider
from src.data.db import (
    get_observations,
    get_unresolved_predictions,
    init_db,
    save_observations,
    save_prediction,
    save_prediction_evaluation,
    update_prediction_status,
)
from src.data.yfinance_provider import YahooFinanceProvider
from src.security.validators import (
    SecurityValidationError,
    assert_finite_number,
    validate_exchange,
    validate_session_date,
    validate_ticker,
)


class PredictionTracker:
    """Manages the full lifecycle of predictions from generation to reconciliation."""

    def __init__(
        self,
        provider: Optional[BaseMarketDataProvider] = None,
        db_path: Optional[Path] = None,
    ):
        self.provider = provider or YahooFinanceProvider()
        self.db_path = db_path or DATABASE_PATH
        init_db(self.db_path)

    def record_prediction(
        self,
        ticker: str,
        exchange: str,
        forecast_origin_session: str,
        origin_price: float,
        horizon_sessions: int,
        target_session_date: str,
        predicted_price: float,
        model_name: str,
        model_version: str,
        reproducibility_ref: Optional[str] = None,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
        confidence_level: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create and store an immutable prediction record with strict input validation."""
        val_ticker = validate_ticker(ticker)
        val_exchange = validate_exchange(exchange)
        val_origin_session = validate_session_date(forecast_origin_session)
        val_target_session = validate_session_date(target_session_date)
        if isinstance(origin_price, bool) or isinstance(predicted_price, bool):
            raise SecurityValidationError("origin_price and predicted_price must be numeric, not bool.")
        val_origin_price = assert_finite_number(origin_price, "origin_price")
        val_predicted_price = assert_finite_number(predicted_price, "predicted_price")
        if val_origin_price <= 0 or val_predicted_price <= 0:
            raise SecurityValidationError("origin_price and predicted_price must be strictly positive.")

        if (
            isinstance(horizon_sessions, bool)
            or not isinstance(horizon_sessions, Integral)
            or int(horizon_sessions) < 1
        ):
            raise SecurityValidationError(f"horizon_sessions must be >= 1 (integer), got {horizon_sessions}")
        val_horizon = int(horizon_sessions)
        if val_target_session <= val_origin_session:
            raise SecurityValidationError(
                f"target_session_date ({val_target_session}) must be strictly after "
                f"forecast_origin_session ({val_origin_session})."
            )

        if not isinstance(model_name, str) or not model_name.strip():
            raise SecurityValidationError("model_name must be a non-empty string.")
        if not isinstance(model_version, str) or not model_version.strip():
            raise SecurityValidationError("model_version must be a non-empty string.")

        if isinstance(lower_bound, bool):
            raise SecurityValidationError(f"lower_bound must be numeric, not bool: {lower_bound!r}")
        if isinstance(upper_bound, bool):
            raise SecurityValidationError(f"upper_bound must be numeric, not bool: {upper_bound!r}")
        val_lower = assert_finite_number(lower_bound, "lower_bound") if lower_bound is not None else None
        val_upper = assert_finite_number(upper_bound, "upper_bound") if upper_bound is not None else None
        if val_lower is not None and val_lower <= 0:
            raise SecurityValidationError(f"lower_bound must be strictly positive, got {val_lower}")
        if val_upper is not None and val_upper <= 0:
            raise SecurityValidationError(f"upper_bound must be strictly positive, got {val_upper}")
        if val_lower is not None and val_upper is not None and val_lower > val_upper:
            raise SecurityValidationError(
                f"lower_bound ({val_lower}) cannot exceed upper_bound ({val_upper})."
            )

        if isinstance(confidence_level, bool):
            raise SecurityValidationError(
                f"confidence_level must be strictly between 0 and 1, got {confidence_level!r}"
            )
        val_conf = assert_finite_number(confidence_level, "confidence_level") if confidence_level is not None else None
        if val_conf is not None and not (0.0 < val_conf < 1.0):
            raise SecurityValidationError(
                f"confidence_level must be strictly between 0 and 1, got {val_conf}"
            )

        cfg = SUPPORTED_EXCHANGES[val_exchange]
        prediction_id = str(uuid.uuid4())
        horizon_type = f"{val_horizon}_SESSION" if val_horizon == 1 else f"{val_horizon}_SESSIONS"
        now_ts = datetime.now().isoformat()

        record = {
            "prediction_id": prediction_id,
            "ticker": val_ticker,
            "exchange": val_exchange,
            "currency": cfg.currency,
            "forecast_origin_timestamp": now_ts,
            "forecast_origin_session": val_origin_session,
            "origin_price": val_origin_price,
            "horizon_type": horizon_type,
            "horizon_sessions": val_horizon,
            "target_session_date": val_target_session,
            "predicted_price": val_predicted_price,
            "lower_bound": val_lower,
            "upper_bound": val_upper,
            "confidence_level": val_conf,
            "model_name": model_name,
            "model_version": model_version,
            "adjustment_convention": "ADJUSTED_CLOSE",
            "reproducibility_ref": reproducibility_ref or "",
            "status": STATUS_PENDING,
        }

        save_prediction(record, db_path=self.db_path)
        return record

    def evaluate_pending_predictions(self) -> Dict[str, Any]:
        """Evaluate all eligible pending predictions against actual market observations.

        Idempotent: Can be executed repeatedly without corrupting or duplicating evaluations.
        Uses indexed SQL filtering and per-batch (ticker, target_date) lookup memoization.
        """
        unresolved = get_unresolved_predictions(db_path=self.db_path)
        if unresolved.empty:
            return {"evaluated": 0, "awaiting": 0, "pending": 0, "failed": 0}

        evaluated_count = 0
        awaiting_count = 0
        pending_count = 0
        failed_count = 0

        today_str = datetime.now().strftime("%Y-%m-%d")
        price_cache: Dict[Tuple[str, str], Tuple[Optional[float], str]] = {}

        for _, pred in unresolved.iterrows():
            pred_id = pred["prediction_id"]
            ticker = pred["ticker"]
            exchange = pred["exchange"]
            raw_target_date = pred["target_session_date"]
            try:
                target_date = validate_session_date(str(raw_target_date)) if not pd.isna(raw_target_date) else ""
            except SecurityValidationError:
                target_date = ""
            try:
                origin_price = float(pred["origin_price"]) if not pd.isna(pred["origin_price"]) else float("nan")
            except (TypeError, ValueError):
                origin_price = float("nan")
            try:
                pred_price = float(pred["predicted_price"]) if not pd.isna(pred["predicted_price"]) else float("nan")
            except (TypeError, ValueError):
                pred_price = float("nan")

            if not target_date or not (
                math.isfinite(origin_price)
                and origin_price > 0
                and math.isfinite(pred_price)
                and pred_price > 0
            ):
                update_prediction_status(pred_id, STATUS_FAILED, db_path=self.db_path)
                failed_count += 1
                continue

            # 1. Check if target session is in the future
            if target_date > today_str:
                pending_count += 1
                continue

            # 2. Resolve actual price (memoized per (ticker, target_date) within batch)
            cache_key = (ticker, target_date)
            if cache_key in price_cache:
                actual_price, source = price_cache[cache_key]
            else:
                obs_df = get_observations(
                    ticker=ticker,
                    start_date=target_date,
                    end_date=target_date,
                    db_path=self.db_path,
                )

                actual_price = None
                source = "SQLite_Cache"
                if not obs_df.empty and not pd.isna(obs_df[PRICE_COLUMN].iloc[0]):
                    try:
                        actual_price = float(obs_df[PRICE_COLUMN].iloc[0])
                        source = "SQLite_Cache"
                    except (TypeError, ValueError):
                        actual_price = None
                else:
                    # 3. Query provider to see if target session is available
                    try:
                        end_fetch = (pd.Timestamp(target_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                        fetched_df, _ = self.provider.fetch_historical_data(
                            ticker=ticker,
                            exchange=exchange,
                            start_date=target_date,
                            end_date=end_fetch,
                        )
                        if not fetched_df.empty:
                            save_observations(fetched_df, db_path=self.db_path)
                            target_row = fetched_df[fetched_df["session_date"] == target_date]
                            if not target_row.empty:
                                actual_price = float(target_row[PRICE_COLUMN].iloc[0])
                                source = self.provider.name
                    except Exception:
                        actual_price = None

                price_cache[cache_key] = (actual_price, source)


            # 4. If actual price is still unavailable or non-finite, mark as awaiting
            if actual_price is None or not math.isfinite(actual_price) or actual_price <= 0:
                update_prediction_status(
                    pred_id, STATUS_AWAITING_ACTUAL, db_path=self.db_path
                )
                awaiting_count += 1
                continue

            # 5. Price confirmed: calculate exact evaluation metrics
            abs_err = abs(pred_price - actual_price)
            denom = max(actual_price, 1e-8)
            pct_err = (abs_err / denom) * 100.0

            actual_dir = int(np.sign(actual_price - origin_price))
            pred_dir = int(np.sign(pred_price - origin_price))
            dir_correct = bool(actual_dir == pred_dir)

            eval_record = {
                "prediction_id": pred_id,
                "actual_price": actual_price,
                "actual_source": source,
                "actual_observed_at": datetime.now().isoformat(),
                "absolute_error": round(abs_err, 4),
                "percentage_error": round(pct_err, 2),
                "actual_direction": actual_dir,
                "predicted_direction": pred_dir,
                "direction_correct": dir_correct,
            }

            save_prediction_evaluation(eval_record, db_path=self.db_path)
            evaluated_count += 1

        return {
            "evaluated": evaluated_count,
            "awaiting": awaiting_count,
            "pending": pending_count,
            "failed": failed_count,
        }
