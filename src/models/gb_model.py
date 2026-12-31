"""Gradient Boosting forecasting model for NextOmni Stock.

Implements a non-linear tree ensemble using scikit-learn's HistGradientBoostingRegressor
with StandardScaler normalization fitted strictly on training folds to eliminate lookahead bias.
"""

import numbers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseForecaster


class GradientBoostingForecaster(BaseForecaster):
    """Non-linear Gradient Boosted Decision Tree model for stock price forecasting.

    Learns non-linear interactions across technical, volatility, and volume indicators.
    Predicts expected forward return r_{t+k} = (P_{t+k} - P_t) / P_t,
    and converts to future price level: P_pred = P_t * (1 + r_pred).
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 15,
        l2_regularization: float = 1.0,
        max_iter: int = 50,
        random_state: int = 42,
        model_version: str = "1.0.0",
    ):
        super().__init__(model_version=model_version)
        if max_depth is not None and (
            isinstance(max_depth, bool) or not isinstance(max_depth, numbers.Integral) or int(max_depth) < 1
        ):
            raise ValueError(f"max_depth must be >= 1 or None, got {max_depth}.")
        if isinstance(min_samples_leaf, bool) or not isinstance(min_samples_leaf, numbers.Integral) or int(min_samples_leaf) < 1:
            raise ValueError(f"min_samples_leaf must be >= 1, got {min_samples_leaf}.")
        if (
            isinstance(l2_regularization, bool)
            or not isinstance(l2_regularization, numbers.Real)
            or not np.isfinite(l2_regularization)
            or l2_regularization < 0.0
        ):
            raise ValueError(f"l2_regularization must be finite and >= 0, got {l2_regularization}.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, numbers.Integral) or int(max_iter) < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, numbers.Integral)
        ):
            raise ValueError(f"random_state must be an integer or None, got {random_state}.")
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state) if random_state is not None else None

        self.scaler = StandardScaler()
        self.model = HistGradientBoostingRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_iter=max_iter,
            random_state=random_state,
        )
        self.lower_quantile_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.10,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_iter=max_iter,
            random_state=random_state,
        )
        self.upper_quantile_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.90,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_iter=max_iter,
            random_state=random_state,
        )
        self.feature_names: List[str] = []
        self._last_X_train_scaled: Optional[np.ndarray] = None
        self._last_y_train: Optional[np.ndarray] = None
        self.residual_std_: float = 0.015
        self._quantile_fitted: bool = False

    @property
    def model_name(self) -> str:
        return "HistGradientBoosting"

    def _prepare_features(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        is_fit: bool = False,
    ) -> np.ndarray:
        """Convert DataFrame or ndarray to a finite 2D float matrix matching feature_names."""
        if isinstance(X, pd.DataFrame):
            if is_fit:
                self.feature_names = list(X.columns)
                arr = X.to_numpy(dtype=float)
            else:
                missing = [col for col in self.feature_names if col not in X.columns]
                if missing:
                    raise ValueError(f"Missing required feature columns for prediction: {missing}")
                arr = X[self.feature_names].to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError(f"Expected 1D or 2D feature array, got {arr.ndim}D.")
            if is_fit:
                self.feature_names = [f"f{i}" for i in range(arr.shape[1])]
            elif arr.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"Feature count mismatch: expected {len(self.feature_names)}, got {arr.shape[1]}."
                )
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _validate_predict_origin(
        p_origin: Union[pd.Series, np.ndarray, float],
        n_samples: int,
    ) -> np.ndarray:
        """Validate prediction origin prices are finite, strictly positive, and length-compatible."""
        if isinstance(p_origin, bool):
            raise ValueError("p_origin must be a finite positive price, got bool.")
        p_raw = np.asarray(p_origin, dtype=float)
        if p_raw.ndim == 0:
            p_val = float(p_raw)
            if not np.isfinite(p_val) or p_val <= 0.0:
                raise ValueError(f"p_origin must be finite and strictly positive, got {p_origin}.")
            return np.full(n_samples, p_val, dtype=float)
        p_flat = p_raw.ravel()
        if len(p_flat) != n_samples:
            raise ValueError(
                f"p_origin length mismatch: len(X)={n_samples}, len(p_origin)={len(p_flat)}."
            )
        if not np.all(np.isfinite(p_flat)) or not np.all(p_flat > 0.0):
            raise ValueError("All p_origin values must be finite and strictly positive.")
        return p_flat

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_target_price: Union[np.ndarray, pd.Series],
        p_origin: Union[float, np.ndarray, pd.Series],
        fit_quantiles: bool = True,
        **kwargs: Any,
    ) -> "GradientBoostingForecaster":
        """Fit StandardScaler, point regressor, and optionally empirical quantile trees on training data."""
        X_arr = self._prepare_features(X, is_fit=True)
        n = len(X_arr)
        if n == 0:
            raise ValueError("Cannot fit GradientBoostingForecaster on an empty dataset.")

        # Target variable: fractional percentage return
        y_t = np.asarray(y_target_price, dtype=float).ravel()
        p_raw = np.asarray(p_origin, dtype=float)
        p_o = np.full(n, float(p_raw), dtype=float) if p_raw.ndim == 0 else p_raw.ravel()
        if len(y_t) != n or len(p_o) != n:
            raise ValueError(
                f"Mismatched lengths in fit(): len(X)={n}, len(y)={len(y_t)}, len(p_origin)={len(p_o)}."
            )

        valid_mask = np.isfinite(y_t) & np.isfinite(p_o) & (p_o > 0.0)
        if not np.any(valid_mask):
            raise ValueError("Cannot fit GradientBoostingForecaster: no finite target returns with positive p_origin.")
        X_arr = X_arr[valid_mask]
        y_return = (y_t[valid_mask] - p_o[valid_mask]) / p_o[valid_mask]

        # 1. Fit scaler strictly on training features (ZERO DATA LEAKAGE)
        X_scaled = self.scaler.fit_transform(X_arr)

        # 2. Fit tree ensemble point predictor
        self.model.fit(X_scaled, y_return)
        residuals = y_return - self.model.predict(X_scaled)
        finite_res = residuals[np.isfinite(residuals)]
        self.residual_std_ = max(float(np.std(finite_res)), 1e-4) if len(finite_res) > 1 else 0.015

        # 3. Fit non-parametric quantile regressors (10th and 90th percentiles for 80% CI)
        if fit_quantiles:
            try:
                self.lower_quantile_model.fit(X_scaled, y_return)
                self.upper_quantile_model.fit(X_scaled, y_return)
                self._quantile_fitted = True
            except Exception:
                self._quantile_fitted = False
        else:
            self._quantile_fitted = False

        self._fitted = True
        self._last_X_train_scaled = X_scaled
        self._last_y_train = y_return
        return self

    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[pd.Series, np.ndarray, float],
    ) -> np.ndarray:
        """Generate predicted prices P_{t+k} = P_t * (1 + r_pred)."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling predict.")

        # Transform using training scaler (NO DATA LEAKAGE)
        X_arr = self._prepare_features(X, is_fit=False)
        if len(X_arr) == 0:
            raise ValueError("Cannot predict on an empty feature matrix.")
        p_orig = self._validate_predict_origin(p_origin, len(X_arr))
        X_scaled = self.scaler.transform(X_arr)

        # Predict future return
        pred_return = self.model.predict(X_scaled)

        pred_price = np.maximum(p_orig * (1.0 + pred_return), 0.01)
        return pred_price

    def predict_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[pd.Series, np.ndarray, float],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict price levels and physically non-negative confidence interval bounds.

        Leverages non-parametric quantile regression for 80% CI (10th/90th percentiles)
        to capture asymmetric return skewness, falling back to residual standard error
        for arbitrary confidence levels.
        """
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling predict_interval.")
        if (
            isinstance(confidence_level, bool)
            or not isinstance(confidence_level, numbers.Real)
            or not np.isfinite(confidence_level)
            or not (0.0 < confidence_level < 1.0)
        ):
            raise ValueError(f"confidence_level must be strictly in (0, 1), got {confidence_level}")

        X_arr = self._prepare_features(X, is_fit=False)
        if len(X_arr) == 0:
            raise ValueError("Cannot predict intervals on an empty feature matrix.")
        p_orig = self._validate_predict_origin(p_origin, len(X_arr))
        X_scaled = self.scaler.transform(X_arr)
        pred_return = self.model.predict(X_scaled)
        pred_price = np.maximum(p_orig * (1.0 + pred_return), 0.01)

        # 1. Use empirical quantile trees when evaluating 80% CI
        if abs(confidence_level - 0.80) < 1e-4 and getattr(self, "_quantile_fitted", False):
            q_lower_return = self.lower_quantile_model.predict(X_scaled)
            q_upper_return = self.upper_quantile_model.predict(X_scaled)
            lower_price = np.maximum(p_orig * (1.0 + q_lower_return), 0.01)
            upper_price = np.maximum(p_orig * (1.0 + q_upper_return), 0.01)
            # Enforce monotonicity: 0.01 <= lower <= pred <= upper
            lower_price = np.minimum(lower_price, pred_price)
            upper_price = np.maximum(upper_price, pred_price)
            return pred_price, lower_price, upper_price

        # 2. Parametric Gaussian residual fallback for arbitrary confidence levels
        from scipy import stats
        z = float(stats.norm.ppf(0.5 + confidence_level / 2.0))
        lower_return = pred_return - (z * self.residual_std_)
        upper_return = pred_return + (z * self.residual_std_)
        lower_price = np.minimum(np.maximum(p_orig * (1.0 + lower_return), 0.01), pred_price)
        upper_price = np.maximum(p_orig * (1.0 + upper_return), pred_price)
        return pred_price, lower_price, upper_price

    def get_feature_importances(self) -> Dict[str, float]:
        """Compute permutation feature importances on the training fold."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted to inspect feature importances.")

        if self._last_X_train_scaled is not None and self._last_y_train is not None:
            res = permutation_importance(
                self.model,
                self._last_X_train_scaled,
                self._last_y_train,
                n_repeats=5,
                random_state=self.random_state,
            )
            return {
                name: round(float(imp), 6)
                for name, imp in zip(self.feature_names, res.importances_mean)
            }

        return {name: 0.0 for name in self.feature_names}

    def explain_forecast(
        self,
        X: Union[np.ndarray, pd.DataFrame],
    ) -> Dict[str, float]:
        """Compute additive feature attribution decomposition to expected return."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling explain_forecast.")

        x_all = self._prepare_features(X, is_fit=False)
        if len(x_all) == 0:
            raise ValueError("Cannot explain forecast on an empty feature matrix.")
        x_mat = x_all[-1:]
        x_scaled = self.scaler.transform(x_mat)
        pred_return = float(self.model.predict(x_scaled)[0])

        zero_baseline = np.zeros_like(x_scaled)
        base_return = float(self.model.predict(zero_baseline)[0])
        excess_return = pred_return - base_return

        # Vectorized single-feature perturbations in one batched predict() call
        n_features = len(self.feature_names)
        if n_features > 0:
            perturbed_batch = np.diag(x_scaled[0])
            deltas = (self.model.predict(perturbed_batch) - base_return).tolist()
        else:
            deltas = []

        sum_deltas = sum(deltas)
        contributions: Dict[str, float] = {
            "intercept": round(base_return, 6),
        }

        if abs(sum_deltas) > 1e-9:
            scale_factor = excess_return / sum_deltas
            for name, delta_i in zip(self.feature_names, deltas):
                contributions[name] = round(float(delta_i * scale_factor), 6)
        else:
            n_features = len(self.feature_names)
            alloc = excess_return / max(n_features, 1)
            for name in self.feature_names:
                contributions[name] = round(float(alloc), 6)

        return contributions

    def save(
        self,
        file_path: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Persist trained model, quantile regressors, scaler, and hyperparameters to disk."""
        from src.security.validators import validate_model_filepath

        path = validate_model_filepath(file_path, base_dir=base_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "max_depth": self.max_depth,
                "min_samples_leaf": self.min_samples_leaf,
                "l2_regularization": self.l2_regularization,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
                "feature_names": self.feature_names,
                "scaler": self.scaler,
                "model": self.model,
                "lower_quantile_model": getattr(self, "lower_quantile_model", None),
                "upper_quantile_model": getattr(self, "upper_quantile_model", None),
                "quantile_fitted": getattr(self, "_quantile_fitted", False),
                "residual_std": getattr(self, "residual_std_", 0.015),
            },
            path,
        )
        from src.security.audit import sign_model_artifact
        sign_model_artifact(path)
        return path

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
        verify_signature: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> "GradientBoostingForecaster":
        """Load persisted model artifact and quantile regressors from disk after path & signature validation."""
        from src.security.audit import verify_model_artifact
        from src.security.validators import SecurityValidationError, validate_model_filepath

        path = validate_model_filepath(file_path, base_dir=base_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        if verify_signature:
            if not verify_model_artifact(path):
                raise SecurityValidationError(f"Cryptographic signature check failed or missing .sig for {path}")
        data = joblib.load(path)
        if not isinstance(data, dict) or not {"feature_names", "scaler", "model"}.issubset(data):
            raise ValueError(f"Invalid or corrupted GradientBoostingForecaster artifact: {path}")
        instance = cls(
            max_depth=data.get("max_depth", 3),
            min_samples_leaf=data.get("min_samples_leaf", 15),
            l2_regularization=data.get("l2_regularization", 1.0),
            max_iter=data.get("max_iter", 50),
            random_state=data.get("random_state", 42),
            model_version=data.get("model_version", "1.0.0"),
        )
        instance.feature_names = data["feature_names"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        if "lower_quantile_model" in data and data["lower_quantile_model"] is not None:
            instance.lower_quantile_model = data["lower_quantile_model"]
        if "upper_quantile_model" in data and data["upper_quantile_model"] is not None:
            instance.upper_quantile_model = data["upper_quantile_model"]
        instance._quantile_fitted = data.get("quantile_fitted", False)
        instance.residual_std_ = data.get("residual_std", 0.015)
        instance._fitted = True
        return instance
