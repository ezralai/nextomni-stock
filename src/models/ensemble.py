"""Convex ensemble meta-forecaster combining Linear and Gradient Boosting models.

Solves for optimal non-negative convex blending weights (w_lin + w_gb = 1, w >= 0)
using leak-free out-of-fold training fold cross-predictions, achieving lower variance
and superior risk-adjusted alpha across market regimes.
"""

import numbers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.models.base_model import BaseForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.security.audit import sign_model_artifact, verify_model_artifact
from src.security.validators import SecurityValidationError, validate_model_filepath


class ConvexEnsembleForecaster(BaseForecaster):
    """Blends Ridge regression and HistGradientBoosting regressors with convex weighting."""

    def __init__(
        self,
        linear_forecaster: Optional[LinearRegressionForecaster] = None,
        gb_forecaster: Optional[GradientBoostingForecaster] = None,
        weights: Optional[Tuple[float, float]] = None,
        n_splits: int = 3,
        purge_gap: int = 0,
        model_version: str = "1.0.0",
    ):
        super().__init__(model_version=model_version)
        self.linear_model = linear_forecaster or LinearRegressionForecaster(model_version=model_version)
        self.gb_model = gb_forecaster or GradientBoostingForecaster(model_version=model_version)
        # (w_linear, w_gradient_boosting)
        if weights is not None:
            if len(weights) != 2:
                raise ValueError(f"weights must be a 2-tuple (w_linear, w_gb), got {weights}.")
            if isinstance(weights[0], bool) or isinstance(weights[1], bool):
                raise ValueError(f"weights must be finite, non-negative numbers (not bool), got {weights}.")
            w0, w1 = float(weights[0]), float(weights[1])
            if not (np.isfinite(w0) and np.isfinite(w1)) or w0 < 0.0 or w1 < 0.0 or (w0 + w1) <= 0.0:
                raise ValueError(f"weights must be finite, non-negative, and sum to > 0, got {weights}.")
            w_sum = w0 + w1
            self.weights = (w0 / w_sum, w1 / w_sum)
        else:
            self.weights = (0.5, 0.5)
        if isinstance(n_splits, bool) or not isinstance(n_splits, numbers.Integral) or int(n_splits) < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits}.")
        if isinstance(purge_gap, bool) or not isinstance(purge_gap, numbers.Integral) or int(purge_gap) < 0:
            raise ValueError(f"purge_gap must be an integer >= 0, got {purge_gap}.")
        self.n_splits = int(n_splits)
        self.purge_gap = int(purge_gap)
        self.residual_std_: float = 0.015

    @property
    def model_name(self) -> str:
        return "ConvexEnsemble(Ridge+HistGB)"

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_target_price: Union[np.ndarray, pd.Series],
        p_origin: Union[float, np.ndarray, pd.Series],
        fit_quantiles: bool = True,
        purge_gap: Optional[int] = None,
        **kwargs: Any,
    ) -> "ConvexEnsembleForecaster":
        """Fit ensemble by estimating purged chronological OOF meta-weights in return space."""
        X_df = pd.DataFrame(X).copy().reset_index(drop=True)
        y_arr = np.asarray(y_target_price, dtype=float).ravel()
        p_raw = np.asarray(p_origin, dtype=float)
        n_samples = len(X_df)
        if n_samples == 0:
            raise ValueError("Cannot fit ConvexEnsembleForecaster on an empty dataset.")
        if p_raw.ndim == 0:
            p_arr = np.full(n_samples, float(p_raw), dtype=float)
        else:
            p_arr = p_raw.ravel()
        if len(y_arr) != n_samples or len(p_arr) != n_samples:
            raise ValueError(
                f"Mismatched lengths in fit(): len(X)={n_samples}, len(y)={len(y_arr)}, len(p_origin)={len(p_arr)}."
            )

        valid_rows = np.isfinite(y_arr) & np.isfinite(p_arr) & (p_arr > 0.0)
        if not np.all(valid_rows):
            X_df = X_df.loc[valid_rows].reset_index(drop=True)
            y_arr = y_arr[valid_rows]
            p_arr = p_arr[valid_rows]
            n_samples = len(X_df)
        if n_samples == 0:
            raise ValueError("No valid finite training observations with positive p_origin.")

        target_returns = (y_arr - p_arr) / np.maximum(p_arr, 1e-6)
        if purge_gap is not None and (
            isinstance(purge_gap, bool) or not isinstance(purge_gap, numbers.Integral) or int(purge_gap) < 0
        ):
            raise ValueError(f"purge_gap must be an integer >= 0, got {purge_gap}.")
        eff_purge = self.purge_gap if purge_gap is None else int(purge_gap)
        min_fold_size = max(10, min(20, n_samples // 3))
        first_val_idx = min_fold_size + eff_purge

        oof_residuals: Optional[np.ndarray] = None

        if n_samples >= 20 and n_samples > first_val_idx:
            step = max(1, (n_samples - first_val_idx) // self.n_splits)
            oof_r_lin_list: List[np.ndarray] = []
            oof_r_gb_list: List[np.ndarray] = []
            oof_y_list: List[np.ndarray] = []

            for i in range(self.n_splits):
                val_start = first_val_idx + i * step
                purged_train_end = val_start - eff_purge
                val_end = min(n_samples, val_start + step if i < self.n_splits - 1 else n_samples)

                if val_end <= val_start or purged_train_end < 10:
                    break

                X_tr, y_tr, p_tr = (
                    X_df.iloc[:purged_train_end],
                    y_arr[:purged_train_end],
                    p_arr[:purged_train_end],
                )
                X_val, p_val = X_df.iloc[val_start:val_end], p_arr[val_start:val_end]

                m_lin = LinearRegressionForecaster(
                    alpha=self.linear_model.alpha, model_version=self.model_version
                )
                m_lin.fit(X_tr, y_tr, p_tr)
                pred_lin_p = m_lin.predict(X_val, p_val)

                m_gb = GradientBoostingForecaster(
                    max_depth=self.gb_model.max_depth,
                    min_samples_leaf=self.gb_model.min_samples_leaf,
                    l2_regularization=self.gb_model.l2_regularization,
                    max_iter=self.gb_model.max_iter,
                    random_state=self.gb_model.random_state,
                    model_version=self.model_version,
                )
                m_gb.fit(X_tr, y_tr, p_tr, fit_quantiles=False)
                pred_gb_p = m_gb.predict(X_val, p_val)

                oof_r_lin_list.append((pred_lin_p - p_val) / np.maximum(p_val, 1e-6))
                oof_r_gb_list.append((pred_gb_p - p_val) / np.maximum(p_val, 1e-6))
                oof_y_list.append(target_returns[val_start:val_end])

            if oof_y_list:
                r_lin = np.concatenate(oof_r_lin_list)
                r_gb = np.concatenate(oof_r_gb_list)
                r_true = np.concatenate(oof_y_list)

                # Solve closed-form convex bounded combination in stationary return space:
                # min_{w in [0, 1]} || r_true - (w * r_lin + (1 - w) * r_gb) ||^2
                diff_pred = r_lin - r_gb
                target_diff = r_true - r_gb
                denom = float(np.dot(diff_pred, diff_pred))

                if denom <= 1e-12:
                    w_linear = 0.5
                else:
                    w_linear = float(np.clip(np.dot(target_diff, diff_pred) / denom, 0.0, 1.0))

                w_gb = 1.0 - w_linear
                self.weights = (round(w_linear, 4), round(w_gb, 4))
                oof_blend = self.weights[0] * r_lin + self.weights[1] * r_gb
                oof_residuals = r_true - oof_blend
            else:
                self.weights = (0.5, 0.5)
        else:
            self.weights = (0.5, 0.5)

        # Fit submodels on full training set
        self.linear_model.fit(X_df, y_arr, p_arr)
        self.gb_model.fit(X_df, y_arr, p_arr, fit_quantiles=fit_quantiles)

        if oof_residuals is not None and len(oof_residuals) > 1:
            finite_oof = oof_residuals[np.isfinite(oof_residuals)]
            self.residual_std_ = max(float(np.std(finite_oof)), 1e-4) if len(finite_oof) > 1 else 0.015
        else:
            pred_full = self.weights[0] * self.linear_model.predict(X_df, p_arr) + self.weights[1] * self.gb_model.predict(X_df, p_arr)
            pred_ret = (pred_full - p_arr) / np.maximum(p_arr, 1e-6)
            res = target_returns - pred_ret
            finite_res = res[np.isfinite(res)]
            self.residual_std_ = max(float(np.std(finite_res)), 1e-4) if len(finite_res) > 1 else 0.015

        self._fitted = True
        return self

    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[float, np.ndarray, pd.Series],
    ) -> np.ndarray:
        """Predict prices as convex combination of linear and gradient boosting models."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict.")
        p_lin = self.linear_model.predict(X, p_origin)
        p_gb = self.gb_model.predict(X, p_origin)
        w_lin, w_gb = self.weights
        return np.maximum(0.01, w_lin * p_lin + w_gb * p_gb)

    def predict_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[float, np.ndarray, pd.Series],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict calibrated confidence interval bounds by convex blending."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict_interval.")
        p_lin, l_lin, u_lin = self.linear_model.predict_interval(X, p_origin, confidence_level)
        p_gb, l_gb, u_gb = self.gb_model.predict_interval(X, p_origin, confidence_level)
        w_lin, w_gb = self.weights

        p_blend = np.maximum(0.01, w_lin * p_lin + w_gb * p_gb)
        l_blend = np.minimum(p_blend, np.maximum(0.01, w_lin * l_lin + w_gb * l_gb))
        u_blend = np.maximum(p_blend, w_lin * u_lin + w_gb * u_gb)
        return p_blend, l_blend, u_blend

    def get_feature_importances(self) -> Dict[str, float]:
        """Combine quantitative feature signals across submodels according to meta-weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling get_feature_importances.")
        w_lin, w_gb = self.weights
        lin_imp = self.linear_model.get_coefficients()
        gb_imp = self.gb_model.get_feature_importances()

        # Normalize linear importances by sum of absolute values
        sum_lin = sum(abs(v) for v in lin_imp.values()) or 1.0
        norm_lin = {k: abs(v) / sum_lin for k, v in lin_imp.items()}

        combined = {}
        all_keys = set(norm_lin.keys()) | set(gb_imp.keys())
        for k in all_keys:
            val = w_lin * norm_lin.get(k, 0.0) + w_gb * gb_imp.get(k, 0.0)
            combined[k] = round(val, 6)

        return combined

    def explain_forecast(
        self,
        X: Union[np.ndarray, pd.DataFrame],
    ) -> Dict[str, float]:
        """Combine submodel additive feature attributions weighted by meta-weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling explain_forecast.")

        w_lin, w_gb = self.weights
        lin_exp = self.linear_model.explain_forecast(X)
        gb_exp = self.gb_model.explain_forecast(X)

        all_keys = set(lin_exp.keys()) | set(gb_exp.keys())
        blended = {}
        for k in all_keys:
            val = w_lin * lin_exp.get(k, 0.0) + w_gb * gb_exp.get(k, 0.0)
            blended[k] = round(float(val), 6)
        return blended

    def save(
        self,
        filepath: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Serialize ensemble model with path traversal check and HMAC-SHA256 signature."""
        path = validate_model_filepath(filepath, base_dir=base_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_version": self.model_version,
            "weights": self.weights,
            "purge_gap": self.purge_gap,
            "residual_std": getattr(self, "residual_std_", 0.015),
            "linear_model": self.linear_model,
            "gb_model": self.gb_model,
            "is_fitted": self._fitted,
        }
        joblib.dump(payload, path)
        # Create cryptographic signature sidecar
        sign_model_artifact(path)
        return path

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        verify_signature: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> "ConvexEnsembleForecaster":
        """Load serialized ensemble model, validating path traversal and HMAC-SHA256 signature."""
        path = validate_model_filepath(filepath, base_dir=base_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        if verify_signature:
            if not verify_model_artifact(path):
                raise SecurityValidationError(
                    f"Cryptographic signature verification failed for model artifact: {path}. Potential tampering detected."
                )

        payload = joblib.load(path)
        if (
            not isinstance(payload, dict)
            or not {"linear_model", "gb_model", "weights"}.issubset(payload)
            or payload["linear_model"] is None
            or payload["gb_model"] is None
        ):
            raise ValueError(f"Invalid or corrupted ConvexEnsembleForecaster artifact: {path}")
        instance = cls(
            linear_forecaster=payload["linear_model"],
            gb_forecaster=payload["gb_model"],
            weights=payload["weights"],
            purge_gap=payload.get("purge_gap", 0),
            model_version=payload.get("model_version", "1.0.0"),
        )
        instance.residual_std_ = float(payload.get("residual_std", 0.015))
        instance._fitted = payload.get("is_fitted", True)
        return instance
