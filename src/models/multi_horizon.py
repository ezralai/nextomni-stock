"""Multi-horizon forecasting engine for NextOmni Stock.

Implements direct forecasting models for:
- 1 Trading Session:  P_{t+1} (Next Day)
- 5 Trading Sessions: P_{t+5} (Next Trading Week)
- 21 Trading Sessions: P_{t+21} (Next Trading Month)

Direct forecasting trains dedicated estimators f_k(X_t) for each horizon k,
preventing the compounding errors inherent to recursive auto-regressive steps.
"""

import math
from pathlib import Path
from typing import Any, Dict, Union
import joblib
import pandas as pd

from src.config import (
    HORIZON_FIVE_SESSIONS,
    HORIZON_NEXT_SESSION,
    HORIZON_TWENTY_ONE_SESSIONS,
    PRICE_COLUMN,
    SUPPORTED_EXCHANGES,
)
from src.analytics.probability import calculate_directional_probability
from src.data.session_status import get_exchange_calendar
from src.evaluation.metrics import (
    calculate_all_metrics,
    calculate_diebold_mariano_test,
    calculate_directional_significance,
)
from src.features.builder import build_feature_matrix
from src.models.adaptive_ensemble import RegimeAdaptiveForecaster
from src.models.base_model import BaseForecaster
from src.models.ensemble import ConvexEnsembleForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.models.splitter import align_forecasting_target
from src.models.stacking import StackingForecaster
from src.security.audit import sign_model_artifact, verify_model_artifact
from src.security.validators import validate_model_family, validate_ticker



class MultiHorizonForecaster:
    """Manages dedicated direct forecasting models across multiple trading horizons."""

    def __init__(
        self,
        model_family: str = "linear",
        alpha: float = 1.0,
        model_version: str = "1.0.0",
        include_microstructure: bool = False,
        **model_kwargs: Any,
    ):
        self.model_family = validate_model_family(model_family)
        self.alpha = alpha
        self.model_version = model_version
        self.include_microstructure = bool(include_microstructure)
        self.model_kwargs = model_kwargs
        self.horizons_map = {
            "1_SESSION": HORIZON_NEXT_SESSION,
            "5_SESSIONS": HORIZON_FIVE_SESSIONS,
            "21_SESSIONS": HORIZON_TWENTY_ONE_SESSIONS,
        }
        self.models: Dict[str, BaseForecaster] = {
            h_key: self._create_forecaster(h_key) for h_key in self.horizons_map
        }
        self.is_fitted: bool = False

    def _create_forecaster(self, horizon_key: str = "1_SESSION") -> BaseForecaster:
        """Instantiate forecaster instance according to configured model family and horizon.

        Applies Horizon-Adaptive Regularization:
        - 1_SESSION: Low signal-to-noise ratio requires strong shrinkage (max_depth=1,
          l2_regularization=20.0, min_samples_leaf=30, max_iter=20) to prevent overfitting daily noise.
        - 5_SESSIONS & 21_SESSIONS: Extended horizons capture persistent trend/momentum signals,
          benefiting from standard tree capacity (max_depth=3, l2=1.0, min_samples_leaf=15, max_iter=50).
        """
        if self.model_family == "gradient_boosting":
            kwargs = dict(self.model_kwargs)
            if horizon_key == "1_SESSION":
                kwargs.setdefault("max_depth", 1)
                kwargs.setdefault("l2_regularization", 20.0)
                kwargs.setdefault("min_samples_leaf", 30)
                kwargs.setdefault("max_iter", 20)
            else:
                kwargs.setdefault("max_depth", 3)
                kwargs.setdefault("l2_regularization", 1.0)
                kwargs.setdefault("min_samples_leaf", 15)
                kwargs.setdefault("max_iter", 50)
            return GradientBoostingForecaster(
                model_version=self.model_version,
                **kwargs,
            )
        if self.model_family == "ensemble":
            kwargs = dict(self.model_kwargs)
            if horizon_key == "1_SESSION":
                kwargs.setdefault("max_depth", 1)
                kwargs.setdefault("l2_regularization", 20.0)
                kwargs.setdefault("min_samples_leaf", 30)
                kwargs.setdefault("max_iter", 20)
            else:
                kwargs.setdefault("max_depth", 3)
                kwargs.setdefault("l2_regularization", 1.0)
                kwargs.setdefault("min_samples_leaf", 15)
                kwargs.setdefault("max_iter", 50)
            lin = LinearRegressionForecaster(alpha=self.alpha, model_version=self.model_version)
            gb = GradientBoostingForecaster(model_version=self.model_version, **kwargs)
            h_sessions = self.horizons_map.get(horizon_key, 1)
            return ConvexEnsembleForecaster(
                linear_forecaster=lin,
                gb_forecaster=gb,
                purge_gap=max(0, int(h_sessions) - 1),
                model_version=self.model_version,
            )
        if self.model_family == "adaptive_ensemble":
            kwargs = dict(self.model_kwargs)
            if horizon_key == "1_SESSION":
                kwargs.setdefault("max_depth", 1)
                kwargs.setdefault("l2_regularization", 20.0)
                kwargs.setdefault("min_samples_leaf", 30)
                kwargs.setdefault("max_iter", 20)
            else:
                kwargs.setdefault("max_depth", 3)
                kwargs.setdefault("l2_regularization", 1.0)
                kwargs.setdefault("min_samples_leaf", 15)
                kwargs.setdefault("max_iter", 50)
            lin = LinearRegressionForecaster(alpha=self.alpha, model_version=self.model_version)
            gb = GradientBoostingForecaster(model_version=self.model_version, **kwargs)
            return RegimeAdaptiveForecaster(
                linear_forecaster=lin,
                gb_forecaster=gb,
                model_version=self.model_version,
            )
        if self.model_family == "stacking":
            kwargs = dict(self.model_kwargs)
            if horizon_key == "1_SESSION":
                kwargs.setdefault("max_depth", 1)
                kwargs.setdefault("l2_regularization", 20.0)
                kwargs.setdefault("min_samples_leaf", 30)
                kwargs.setdefault("max_iter", 20)
            else:
                kwargs.setdefault("max_depth", 3)
                kwargs.setdefault("l2_regularization", 1.0)
                kwargs.setdefault("min_samples_leaf", 15)
                kwargs.setdefault("max_iter", 50)
            lin = LinearRegressionForecaster(alpha=self.alpha, model_version=self.model_version)
            gb = GradientBoostingForecaster(model_version=self.model_version, **kwargs)
            h_sessions = self.horizons_map.get(horizon_key, 1)
            return StackingForecaster(
                linear_forecaster=lin,
                gb_forecaster=gb,
                purge_gap=max(0, int(h_sessions) - 1),
                model_version=self.model_version,
            )
        return LinearRegressionForecaster(
            alpha=self.alpha,
            model_version=self.model_version,
        )


    def fit(self, df: pd.DataFrame) -> "MultiHorizonForecaster":
        """Fit separate direct models for 1-session, 5-session, and 21-session horizons."""
        base_feature_df, feat_cols = build_feature_matrix(
            df,
            include_target=False,
            include_microstructure=self.include_microstructure,
        )

        for h_key, h_sessions in self.horizons_map.items():
            feature_df = align_forecasting_target(
                base_feature_df, horizon_sessions=h_sessions, price_col=PRICE_COLUMN
            )
            trainable = feature_df.dropna(subset=["target_price"]).copy().reset_index(drop=True)

            if len(trainable) < 15:
                raise ValueError(
                    f"Insufficient observations ({len(trainable)}) to train horizon {h_key}."
                )

            self.models[h_key].fit(
                X=trainable[feat_cols],
                y_target_price=trainable["target_price"],
                p_origin=trainable[PRICE_COLUMN],
            )

        self.is_fitted = True
        return self

    def predict_all_horizons(
        self,
        df: pd.DataFrame,
        ticker: str,
        exchange: str,
        confidence_level: float = 0.80,
    ) -> Dict[str, Dict[str, Any]]:
        """Generate out-of-sample predictions across all 3 horizons from latest observation.

        Uses exchange_calendars to resolve exact future target dates and computes
        calibrated confidence intervals.
        """
        if not self.is_fitted:
            raise RuntimeError("MultiHorizonForecaster must be fitted before predict_all_horizons.")

        ticker = validate_ticker(ticker)
        if exchange not in SUPPORTED_EXCHANGES:
            raise ValueError(f"Unsupported exchange '{exchange}'")
        if not math.isfinite(confidence_level) or not (0.0 < float(confidence_level) < 1.0):
            raise ValueError(f"confidence_level must be strictly between 0 and 1, got {confidence_level}")

        cfg = SUPPORTED_EXCHANGES[exchange]
        cal = get_exchange_calendar(exchange)

        # Feature vector for the latest observation
        feature_df, feat_cols = build_feature_matrix(
            df,
            include_target=False,
            include_microstructure=self.include_microstructure,
        )
        if feature_df.empty:
            raise ValueError("Cannot generate forecasts from an empty feature matrix.")

        latest_row = feature_df.iloc[-1]
        latest_features = latest_row[feat_cols].to_frame().T

        origin_session = str(latest_row["session_date"])
        origin_price = float(latest_row[PRICE_COLUMN])
        if not math.isfinite(origin_price) or origin_price <= 0.0:
            raise ValueError(f"Invalid non-positive origin price ({origin_price}) for {ticker}.")
        origin_ts = pd.Timestamp(origin_session)

        # Resolve future trading sessions once for the maximum horizon
        max_h = max(self.horizons_map.values())
        sessions_ahead = cal.sessions_in_range(
            origin_ts, origin_ts + pd.Timedelta(days=max_h * 7)
        )
        sessions_list = list(sessions_ahead)
        try:
            origin_idx = sessions_list.index(origin_ts)
        except ValueError:
            origin_idx = -1

        forecasts = {}

        for h_key, h_sessions in self.horizons_map.items():
            # Resolve target trading session date from precomputed session list
            if origin_idx >= 0 and (origin_idx + h_sessions) < len(sessions_list):
                target_ts = sessions_list[origin_idx + h_sessions]
            else:
                target_ts = origin_ts + pd.Timedelta(days=h_sessions)

            target_date_str = target_ts.strftime("%Y-%m-%d")

            # Predict price and calibrated prediction interval
            model = self.models[h_key]
            pred_arr, low_arr, up_arr = model.predict_interval(
                latest_features, p_origin=origin_price, confidence_level=confidence_level
            )
            predicted_price = float(pred_arr[0])
            lower_bound = float(low_arr[0])
            upper_bound = float(up_arr[0])

            expected_return_pct = round(
                ((predicted_price - origin_price) / origin_price) * 100.0, 2
            )

            # Directional win-probability calibration
            res_std = getattr(model, "residual_std_", 0.02)
            win_prob, conviction_label = calculate_directional_probability(
                expected_return=expected_return_pct / 100.0,
                residual_std=res_std if res_std > 0 else 0.02,
            )

            # Local signal attribution decomposition
            signal_attributions = model.explain_forecast(latest_features)

            forecasts[h_key] = {
                "ticker": ticker,
                "exchange": exchange,
                "currency": cfg.currency,
                "horizon_type": h_key,
                "horizon_sessions": h_sessions,
                "forecast_origin_session": origin_session,
                "origin_price": origin_price,
                "target_session_date": target_date_str,
                "predicted_price": round(predicted_price, 4),
                "lower_bound": round(lower_bound, 4),
                "upper_bound": round(upper_bound, 4),
                "confidence_level": confidence_level,
                "expected_return_pct": expected_return_pct,
                "directional_win_probability": win_prob,
                "conviction_label": conviction_label,
                "signal_attributions": signal_attributions,
                "model_name": f"{model.model_name}_Direct_{h_key}",
                "model_version": self.model_version,
            }

        return self.enforce_term_structure_monotonicity(forecasts)

    @staticmethod
    def enforce_term_structure_monotonicity(
        forecasts: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Enforce physical term-structure diffusion monotonicity across horizons.

        Ensures that uncertainty interval width expands with forecast horizon:
        Width(21) >= Width(5) >= Width(1), scaling as sqrt(horizon_ratio).
        Prevents small-sample quantile estimation noise from producing inverted bands.
        """
        horizon_order = ["1_SESSION", "5_SESSIONS", "21_SESSIONS"]
        present_keys = [k for k in horizon_order if k in forecasts]
        if len(present_keys) <= 1:
            return forecasts

        prev_k = present_keys[0]
        for curr_k in present_keys[1:]:
            prev_f = forecasts[prev_k]
            curr_f = forecasts[curr_k]

            h_prev = max(1, prev_f.get("horizon_sessions", 1))
            h_curr = max(1, curr_f.get("horizon_sessions", 5))
            scale = math.sqrt(h_curr / h_prev)

            prev_pred = float(prev_f["predicted_price"])
            curr_pred = float(curr_f["predicted_price"])

            prev_upper_w = max(0.001, float(prev_f["upper_bound"]) - prev_pred)
            prev_lower_w = max(0.001, prev_pred - float(prev_f["lower_bound"]))

            curr_upper_w = max(0.001, float(curr_f["upper_bound"]) - curr_pred)
            curr_lower_w = max(0.001, curr_pred - float(curr_f["lower_bound"]))

            enforced_upper_w = max(curr_upper_w, prev_upper_w * scale)
            enforced_lower_w = max(curr_lower_w, prev_lower_w * scale)

            curr_f["upper_bound"] = round(curr_pred + enforced_upper_w, 4)
            curr_f["lower_bound"] = round(max(0.01, curr_pred - enforced_lower_w), 4)

            prev_k = curr_k

        return forecasts

    def evaluate_walk_forward_all(
        self,
        df: pd.DataFrame,
        min_train_sessions: int = 120,
        step_size: int = 1,
    ) -> Dict[str, Dict[str, Any]]:
        """Perform purged expanding-window walk-forward evaluations for each horizon."""
        if step_size < 1:
            raise ValueError(f"step_size must be >= 1, got {step_size}.")

        base_feature_df, feat_cols = build_feature_matrix(
            df,
            include_target=False,
            include_microstructure=self.include_microstructure,
        )
        results = {}

        for h_key, h_sessions in self.horizons_map.items():
            feature_df = align_forecasting_target(
                base_feature_df, horizon_sessions=h_sessions, price_col=PRICE_COLUMN
            )
            valid_df = feature_df.dropna(subset=["target_price"]).copy().reset_index(drop=True)

            # Enforce horizon-purged training boundary: row i has target at i + h.
            # Require i + h <= t  <=>  train_end = t - (h - 1).
            purge_gap = max(0, int(h_sessions) - 1)
            first_test_idx = min_train_sessions + purge_gap

            if len(valid_df) <= first_test_idx:
                raise ValueError(
                    f"Dataset ({len(valid_df)}) too small for min_train_sessions + purge_gap "
                    f"({first_test_idx}) on {h_key}."
                )

            X_all = valid_df[feat_cols]
            y_all = valid_df["target_price"].to_numpy(dtype=float)
            p_all = valid_df[PRICE_COLUMN].to_numpy(dtype=float)

            actual_origins = []
            actual_targets = []
            model_preds = []
            baseline_preds = []

            for t in range(first_test_idx, len(valid_df), step_size):
                train_end = t - purge_gap

                forecaster = self._create_forecaster(horizon_key=h_key)
                forecaster.fit(
                    X=X_all.iloc[:train_end],
                    y_target_price=y_all[:train_end],
                    p_origin=p_all[:train_end],
                    fit_quantiles=False,
                )

                p_orig = float(p_all[t])
                p_actual = float(y_all[t])
                p_pred = float(
                    forecaster.predict(X=X_all.iloc[t : t + 1], p_origin=p_orig)[0]
                )

                actual_origins.append(p_orig)
                actual_targets.append(p_actual)
                model_preds.append(p_pred)
                baseline_preds.append(p_orig)

            m_metrics = calculate_all_metrics(actual_origins, actual_targets, model_preds)
            b_metrics = calculate_all_metrics(actual_origins, actual_targets, baseline_preds)
            dm_test = calculate_diebold_mariano_test(
                actual_target=actual_targets,
                model_predicted=model_preds,
                baseline_predicted=baseline_preds,
                horizon=h_sessions,
                loss="mae",
            )
            directional_sig = calculate_directional_significance(
                actual_origin=actual_origins,
                actual_target=actual_targets,
                predicted_target=model_preds,
            )

            results[h_key] = {
                "horizon_sessions": h_sessions,
                "purge_gap": purge_gap,
                "step_size": step_size,
                "walk_forward_steps": len(model_preds),
                "model_metrics": m_metrics,
                "baseline_metrics": b_metrics,
                "dm_test": dm_test,
                "directional_significance": directional_sig,
                "mae_improvement_pct": round(
                    ((b_metrics["mae"] - m_metrics["mae"]) / b_metrics["mae"]) * 100
                    if b_metrics["mae"] > 0
                    else 0.0,
                    2,
                ),
            }

        return results

    def save_models(self, dir_path: Union[str, Path], ticker: str) -> Path:
        """Serialize all direct horizon models to directory with path traversal protection and HMAC signatures."""
        from src.security.validators import assert_safe_model_path, sanitize_path_component, validate_ticker
        val_ticker = validate_ticker(ticker)
        base = Path(dir_path).resolve()
        safe_name = f"multi_horizon_{sanitize_path_component(val_ticker)}"
        path = assert_safe_model_path(base / safe_name, base)
        path.mkdir(parents=True, exist_ok=True)
        meta_file = path / "metadata.joblib"
        joblib.dump(
            {
                "model_family": self.model_family,
                "model_version": self.model_version,
                "alpha": self.alpha,
                "include_microstructure": self.include_microstructure,
                "model_kwargs": self.model_kwargs,
            },
            meta_file,
        )
        sign_model_artifact(meta_file)
        for h_key, model in self.models.items():
            model.save(path / f"{h_key}.joblib")
        return path

    def get_feature_importances(self, horizon_key: str) -> Dict[str, float]:
        """Return quantitative feature importances or coefficients for the given horizon."""
        if horizon_key not in self.models:
            raise ValueError(f"Invalid horizon key '{horizon_key}'")
        model = self.models[horizon_key]
        if hasattr(model, "get_feature_importances"):
            return model.get_feature_importances()
        if hasattr(model, "get_coefficients"):
            return model.get_coefficients()
        return {}

    walk_forward_validate = evaluate_walk_forward_all

    @classmethod
    def load_models(
        cls,
        dir_path: Union[str, Path],
        ticker: str,
        verify_signature: bool = True,
    ) -> "MultiHorizonForecaster":
        """Load all direct horizon models from directory with path traversal and fail-closed signature verification."""
        from src.security.validators import (
            SecurityValidationError,
            assert_safe_model_path,
            sanitize_path_component,
            validate_ticker,
        )
        val_ticker = validate_ticker(ticker)
        base = Path(dir_path).resolve()
        safe_name = f"multi_horizon_{sanitize_path_component(val_ticker)}"
        path = assert_safe_model_path(base / safe_name, base)

        meta_file = path / "metadata.joblib"
        if meta_file.exists():
            if verify_signature and not verify_model_artifact(meta_file):
                raise SecurityValidationError(
                    f"Cryptographic signature check failed or missing .sig for {meta_file}"
                )
            meta = joblib.load(meta_file)
            model_family = meta.get("model_family", "linear")
            model_version = meta.get("model_version", "1.0.0")
            alpha = meta.get("alpha", 1.0)
            include_microstructure = meta.get("include_microstructure", False)
            model_kwargs = meta.get("model_kwargs", {})
            instance = cls(
                model_family=model_family,
                alpha=alpha,
                model_version=model_version,
                include_microstructure=include_microstructure,
                **model_kwargs,
            )
        else:
            instance = cls(model_family="linear")

        if instance.model_family == "gradient_boosting":
            forecaster_cls = GradientBoostingForecaster
        elif instance.model_family == "ensemble":
            forecaster_cls = ConvexEnsembleForecaster
        elif instance.model_family == "adaptive_ensemble":
            forecaster_cls = RegimeAdaptiveForecaster
        elif instance.model_family == "stacking":
            forecaster_cls = StackingForecaster
        else:
            forecaster_cls = LinearRegressionForecaster


        for h_key in instance.horizons_map.keys():
            instance.models[h_key] = forecaster_cls.load(path / f"{h_key}.joblib")
        instance.is_fitted = True
        return instance
