"""Linear regression forecasting model for NextOmni Stock.

Implements an interpretable Ridge/Linear Regression model with StandardScaler
normalization fitted strictly on training data to prevent lookahead leakage.
"""

import numbers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseForecaster


class LinearRegressionForecaster(BaseForecaster):
    """Interpretable Linear Regression / Ridge model for stock price forecasting.

    Predicts expected future return r_{t+k} = (P_{t+k} - P_t) / P_t from normalized features,
    and converts it into the target price prediction:
        P_pred = P_t * (1 + r_pred)
    This formulation prevents non-stationarity bias and ensures scale invariance across exchanges.
    """

    def __init__(self, alpha: float = 1.0, model_version: str = "1.0.0"):
        super().__init__(model_version=model_version)
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not np.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"Ridge alpha must be finite and >= 0, got {alpha}.")
        self.alpha = float(alpha)
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=self.alpha, random_state=42)
        self.feature_names: List[str] = []

    @property
    def model_name(self) -> str:
        return "LinearRegression_Ridge"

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
        **kwargs: Any,
    ) -> "LinearRegressionForecaster":
        """Fit the StandardScaler and Ridge regression strictly on training data.

        Args:
            X: Training feature matrix.
            y_target_price: Actual observed future price P_{t+k}.
            p_origin: Origin price P_t.
        """
        X_arr = self._prepare_features(X, is_fit=True)
        n = len(X_arr)
        if n == 0:
            raise ValueError("Cannot fit LinearRegressionForecaster on an empty dataset.")

        # Target variable: fractional return from t to t+k
        y_t = np.asarray(y_target_price, dtype=float).ravel()
        p_raw = np.asarray(p_origin, dtype=float)
        p_o = np.full(n, float(p_raw), dtype=float) if p_raw.ndim == 0 else p_raw.ravel()
        if len(y_t) != n or len(p_o) != n:
            raise ValueError(
                f"Mismatched lengths in fit(): len(X)={n}, len(y)={len(y_t)}, len(p_origin)={len(p_o)}."
            )

        valid_mask = np.isfinite(y_t) & np.isfinite(p_o) & (p_o > 0.0)
        if not np.any(valid_mask):
            raise ValueError("Cannot fit LinearRegressionForecaster: no finite target returns with positive p_origin.")
        X_arr = X_arr[valid_mask]
        y_return = (y_t[valid_mask] - p_o[valid_mask]) / p_o[valid_mask]

        # 1. Fit scaler strictly on training features
        X_scaled = self.scaler.fit_transform(X_arr)

        # 2. Fit Ridge regression on scaled features and target return
        self.model.fit(X_scaled, y_return)
        residuals = y_return - self.model.predict(X_scaled)
        finite_res = residuals[np.isfinite(residuals)]
        self.residual_std_ = max(float(np.std(finite_res)), 1e-4) if len(finite_res) > 1 else 0.015
        self._fitted = True
        return self

    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[pd.Series, np.ndarray, float],
    ) -> np.ndarray:
        """Generate out-of-sample predicted prices P_{t+k}.

        Applies the previously fitted scaler without re-fitting.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict.")

        # Transform using training scaler (NO DATA LEAKAGE)
        X_arr = self._prepare_features(X, is_fit=False)
        if len(X_arr) == 0:
            raise ValueError("Cannot predict on an empty feature matrix.")
        p_orig = self._validate_predict_origin(p_origin, len(X_arr))
        X_scaled = self.scaler.transform(X_arr)

        # Predict future fractional return r_pred
        pred_return = self.model.predict(X_scaled)

        # Convert predicted return to physically non-negative price level
        pred_price = np.maximum(p_orig * (1.0 + pred_return), 0.01)
        return pred_price

    def predict_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[pd.Series, np.ndarray, float],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict price levels and physically non-negative confidence interval bounds."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_interval.")
        if (
            isinstance(confidence_level, bool)
            or not isinstance(confidence_level, numbers.Real)
            or not np.isfinite(confidence_level)
            or not (0.0 < confidence_level < 1.0)
        ):
            raise ValueError(f"confidence_level must be strictly in (0, 1), got {confidence_level}")

        from scipy import stats
        z = float(stats.norm.ppf(0.5 + float(confidence_level) / 2.0))

        X_arr = self._prepare_features(X, is_fit=False)
        if len(X_arr) == 0:
            raise ValueError("Cannot predict intervals on an empty feature matrix.")
        p_orig = self._validate_predict_origin(p_origin, len(X_arr))
        X_scaled = self.scaler.transform(X_arr)
        pred_return = self.model.predict(X_scaled)

        pred_price = np.maximum(p_orig * (1.0 + pred_return), 0.01)
        lower_return = pred_return - (z * self.residual_std_)
        upper_return = pred_return + (z * self.residual_std_)

        lower_price = np.minimum(np.maximum(p_orig * (1.0 + lower_return), 0.01), pred_price)
        upper_price = np.maximum(p_orig * (1.0 + upper_return), pred_price)
        return pred_price, lower_price, upper_price

    def get_coefficients(self) -> Dict[str, float]:
        """Return regression coefficients beta_j mapped to feature names.

        Allows quantitative analysts to inspect feature importance and directional influence.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted to inspect coefficients.")

        coef_dict = {
            name: round(float(coef), 6)
            for name, coef in zip(self.feature_names, self.model.coef_)
        }
        coef_dict["intercept"] = round(float(self.model.intercept_), 6)
        return coef_dict

    def explain_forecast(
        self,
        X: Union[np.ndarray, pd.DataFrame],
    ) -> Dict[str, float]:
        """Provide exact linear additive feature contributions to expected return."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling explain_forecast.")

        x_all = self._prepare_features(X, is_fit=False)
        if len(x_all) == 0:
            raise ValueError("Cannot explain forecast on an empty feature matrix.")
        x_mat = x_all[-1:]
        x_scaled = self.scaler.transform(x_mat)[0]
        coefs = self.model.coef_
        contributions: Dict[str, float] = {
            "intercept": round(float(self.model.intercept_), 6),
        }
        for name, coef, val in zip(self.feature_names, coefs, x_scaled):
            contributions[name] = round(float(coef * val), 6)
        return contributions

    def save(
        self,
        file_path: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Persist trained model, scaler, and metadata to disk with path-traversal guard and HMAC signature."""
        from src.security.audit import sign_model_artifact
        from src.security.validators import validate_model_filepath

        path = validate_model_filepath(file_path, base_dir=base_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "alpha": self.alpha,
                "feature_names": self.feature_names,
                "scaler": self.scaler,
                "model": self.model,
                "residual_std": getattr(self, "residual_std_", 0.015),
            },
            path,
        )
        sign_model_artifact(path)
        return path

    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
        verify_signature: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> "LinearRegressionForecaster":
        """Load persisted model artifact from disk after path-traversal and signature validation."""
        from src.security.audit import verify_model_artifact
        from src.security.validators import SecurityValidationError, validate_model_filepath

        path = validate_model_filepath(file_path, base_dir=base_dir)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        if verify_signature:
            if not verify_model_artifact(path):
                raise SecurityValidationError(f"Cryptographic signature check failed or missing .sig for {path}")
        data = joblib.load(path)
        if not isinstance(data, dict) or not {"alpha", "model_version", "feature_names", "scaler", "model"}.issubset(data):
            raise ValueError(f"Invalid or corrupted LinearRegressionForecaster artifact: {path}")
        instance = cls(alpha=data["alpha"], model_version=data["model_version"])
        instance.feature_names = data["feature_names"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        instance.residual_std_ = data.get("residual_std", 0.015)
        instance._fitted = True
        return instance
