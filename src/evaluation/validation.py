"""Walk-forward time-series validation engine for NextOmni Stock.

Implements expanding-window chronological cross-validation with side-by-side
baseline benchmarking. Strictly prevents future lookahead leakage.
"""

import math
from numbers import Integral, Real
from typing import Any, Dict
import numpy as np
import pandas as pd

from src.config import PRICE_COLUMN
from src.evaluation.metrics import (
    calculate_all_metrics,
    calculate_diebold_mariano_test,
    calculate_directional_significance,
)
from src.features.builder import build_feature_matrix
from src.models.linear_model import LinearRegressionForecaster


class WalkForwardValidator:
    """Executes chronological expanding-window walk-forward validation."""

    def __init__(
        self,
        min_train_sessions: int = 120,
        step_size: int = 1,
    ):
        if (
            isinstance(min_train_sessions, bool)
            or not isinstance(min_train_sessions, Integral)
            or int(min_train_sessions) < 10
        ):
            raise ValueError(f"min_train_sessions must be >= 10, got {min_train_sessions}")
        if isinstance(step_size, bool) or not isinstance(step_size, Integral) or int(step_size) < 1:
            raise ValueError(f"step_size must be >= 1, got {step_size}")
        self.min_train_sessions = int(min_train_sessions)
        self.step_size = int(step_size)

    def evaluate(
        self,
        df: pd.DataFrame,
        horizon_sessions: int = 1,
        alpha: float = 1.0,
    ) -> Dict[str, Any]:
        """Perform walk-forward validation comparing Linear Regression against Persistence Baseline.

        Args:
            df: Historical observations DataFrame.
            horizon_sessions: Forecast horizon in trading sessions (default: 1).
            alpha: Regularization strength for Ridge regression.

        Returns:
            Dict[str, Any]: Comprehensive out-of-sample comparison report.
        """
        if (
            isinstance(horizon_sessions, bool)
            or not isinstance(horizon_sessions, Integral)
            or int(horizon_sessions) < 1
        ):
            raise ValueError(f"horizon_sessions must be >= 1, got {horizon_sessions}")
        horizon_sessions = int(horizon_sessions)
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, Real)
            or not math.isfinite(float(alpha))
            or float(alpha) <= 0.0
        ):
            raise ValueError(f"alpha must be a finite positive number, got {alpha!r}")
        alpha = float(alpha)

        # 1. Build features and align target
        feature_df, feat_cols = build_feature_matrix(
            df, include_target=True, horizon_sessions=horizon_sessions
        )

        # Drop rows with missing, non-finite, or non-positive origin/target prices
        valid_df = feature_df.dropna(subset=["target_price", PRICE_COLUMN]).copy()
        orig_vals = pd.to_numeric(valid_df[PRICE_COLUMN], errors="coerce").to_numpy(dtype=float)
        targ_vals = pd.to_numeric(valid_df["target_price"], errors="coerce").to_numpy(dtype=float)
        finite_pos_mask = (
            np.isfinite(orig_vals) & (orig_vals > 0) & np.isfinite(targ_vals) & (targ_vals > 0)
        )
        valid_df = valid_df.loc[finite_pos_mask].reset_index(drop=True)

        # Enforce horizon-purged training boundary: row i has target at i + h.
        # For target to be observed at or before test origin t, require i + h <= t,
        # i.e. train_end = t - purge_gap where purge_gap = max(0, horizon_sessions - 1).
        purge_gap = max(0, int(horizon_sessions) - 1)
        first_test_idx = self.min_train_sessions + purge_gap

        if len(valid_df) <= first_test_idx:
            raise ValueError(
                f"Dataset length ({len(valid_df)}) must be greater than "
                f"min_train_sessions + purge_gap ({first_test_idx})."
            )

        origins = []
        target_dates = []
        actual_origins = []
        actual_targets = []
        model_predictions = []
        baseline_predictions = []

        total_sessions = len(valid_df)
        X_all = valid_df[feat_cols]
        y_all = valid_df["target_price"].to_numpy(dtype=float)
        p_all = valid_df[PRICE_COLUMN].to_numpy(dtype=float)
        session_dates = valid_df["session_date"].astype(str).tolist()
        target_session_dates = valid_df["target_session_date"].astype(str).tolist()

        # Purged expanding window walk-forward loop
        for t in range(first_test_idx, total_sessions, self.step_size):
            train_end = t - purge_gap

            # Train linear model strictly on observations whose targets are known <= t
            forecaster = LinearRegressionForecaster(alpha=alpha)
            forecaster.fit(
                X=X_all.iloc[:train_end],
                y_target_price=y_all[:train_end],
                p_origin=p_all[:train_end],
            )

            # Predict for test row
            p_orig = float(p_all[t])
            p_actual_target = float(y_all[t])
            p_model_pred = float(
                forecaster.predict(
                    X=X_all.iloc[t : t + 1],
                    p_origin=p_orig,
                )[0]
            )
            # Baseline benchmark: P_{t+k} = P_t
            p_baseline_pred = p_orig

            origins.append(session_dates[t])
            target_dates.append(target_session_dates[t])
            actual_origins.append(p_orig)
            actual_targets.append(p_actual_target)
            model_predictions.append(p_model_pred)
            baseline_predictions.append(p_baseline_pred)

        # Calculate metrics for Linear Regression
        model_metrics = calculate_all_metrics(
            actual_origin=actual_origins,
            actual_target=actual_targets,
            predicted_target=model_predictions,
        )

        # Calculate metrics for Persistence Baseline on the EXACT same test origins
        baseline_metrics = calculate_all_metrics(
            actual_origin=actual_origins,
            actual_target=actual_targets,
            predicted_target=baseline_predictions,
        )

        # Statistical significance tests vs persistence baseline
        dm_test = calculate_diebold_mariano_test(
            actual_target=actual_targets,
            model_predicted=model_predictions,
            baseline_predicted=baseline_predictions,
            horizon=horizon_sessions,
            loss="mae",
        )
        directional_sig = calculate_directional_significance(
            actual_origin=actual_origins,
            actual_target=actual_targets,
            predicted_target=model_predictions,
        )

        # Compute relative improvements
        base_mae = baseline_metrics["mae"]
        model_mae = model_metrics["mae"]
        mae_improvement_pct = round(
            ((base_mae - model_mae) / base_mae) * 100 if base_mae > 0 else 0.0, 2
        )

        base_rmse = baseline_metrics["rmse"]
        model_rmse = model_metrics["rmse"]
        rmse_improvement_pct = round(
            ((base_rmse - model_rmse) / base_rmse) * 100 if base_rmse > 0 else 0.0, 2
        )

        # Train a final model on all available feature data for coefficients export
        final_forecaster = LinearRegressionForecaster(alpha=alpha)
        final_forecaster.fit(
            X=valid_df[feat_cols],
            y_target_price=valid_df["target_price"],
            p_origin=valid_df[PRICE_COLUMN],
        )

        return {
            "ticker": str(df["ticker"].iloc[0]) if "ticker" in df.columns else "UNKNOWN",
            "exchange": str(df["exchange"].iloc[0]) if "exchange" in df.columns else "UNKNOWN",
            "horizon_sessions": horizon_sessions,
            "purge_gap": purge_gap,
            "step_size": self.step_size,
            "walk_forward_steps": len(model_predictions),
            "evaluation_period_start": origins[0],
            "evaluation_period_end": origins[-1],
            "model_metrics": model_metrics,
            "baseline_metrics": baseline_metrics,
            "mae_improvement_pct": mae_improvement_pct,
            "rmse_improvement_pct": rmse_improvement_pct,
            "dm_test": dm_test,
            "directional_significance": directional_sig,
            "linear_model_coefficients": final_forecaster.get_coefficients(),
            "outperforms_baseline_mae": model_mae < base_mae,
            "directional_alpha_edge": (
                model_metrics["directional_accuracy_pct"]
                > baseline_metrics["directional_accuracy_pct"]
            ),
        }
