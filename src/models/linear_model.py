"""Linear regression forecasting model for NextOmni Stock.

Implements an interpretable Ridge/Linear Regression model with StandardScaler
normalization fitted strictly on training data to prevent lookahead leakage.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import PRICE_COLUMN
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
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, random_state=42)
        self.feature_names: List[str] = []

    @property
    def model_name(self) -> str:
        return "LinearRegression_Ridge"

    def fit(
        self,
        X: pd.DataFrame,
        y_target_price: pd.Series,
        p_origin: pd.Series,
        **kwargs: Any,
    ) -> "LinearRegressionForecaster":
        """Fit the StandardScaler and Ridge regression strictly on training data.

        Args:
            X: Training feature matrix.
            y_target_price: Actual observed future price P_{t+k}.
            p_origin: Origin price P_t.
        """
        self.feature_names = list(X.columns)

        # Target variable: fractional return from t to t+k
        y_t = np.asarray(y_target_price, dtype=float)
        p_o = np.asarray(p_origin, dtype=float)
        y_return = (y_t - p_o) / np.maximum(p_o, 1e-6)

        # 1. Fit scaler strictly on training features
        X_scaled = self.scaler.fit_transform(X)

        # 2. Fit Ridge regression on scaled features and target return
        self.model.fit(X_scaled, y_return)
        residuals = y_return - self.model.predict(X_scaled)
        self.residual_std_ = max(float(np.std(residuals)), 1e-4) if len(residuals) > 1 else 0.015
        self._fitted = True
        return self

    def predict(
        self,
        X: pd.DataFrame,
        p_origin: Union[pd.Series, np.ndarray, float],
    ) -> np.ndarray:
        """Generate out-of-sample predicted prices P_{t+k}.

        Applies the previously fitted scaler without re-fitting.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict.")

        # Transform using training scaler (NO DATA LEAKAGE)
        X_scaled = self.scaler.transform(X[self.feature_names])

        # Predict future fractional return r_pred
        pred_return = self.model.predict(X_scaled)

        p_orig = np.asarray(p_origin, dtype=float)
        # Convert predicted return to physically non-negative price level
        pred_price = np.maximum(p_orig * (1.0 + pred_return), 0.01)
        return pred_price

    def predict_interval(
        self,
        X: pd.DataFrame,
        p_origin: Union[pd.Series, np.ndarray, float],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict price levels and physically non-negative confidence interval bounds."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_interval.")
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"confidence_level must be strictly in (0, 1), got {confidence_level}")

        from scipy import stats
        z = float(stats.norm.ppf(0.5 + confidence_level / 2.0))

        X_scaled = self.scaler.transform(X[self.feature_names])
        pred_return = self.model.predict(X_scaled)
        p_orig = np.asarray(p_origin, dtype=float)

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

        if isinstance(X, pd.DataFrame):
            x_mat = X[self.feature_names].iloc[-1:]
        else:
            x_arr = np.asarray(X)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(1, -1)
            x_mat = x_arr[-1:]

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
        instance = cls(alpha=data["alpha"], model_version=data["model_version"])
        instance.feature_names = data["feature_names"]
        instance.scaler = data["scaler"]
        instance.model = data["model"]
        instance.residual_std_ = data.get("residual_std", 0.015)
        instance._fitted = True
        return instance
