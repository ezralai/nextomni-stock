"""Dynamic Regime-Adaptive Multi-Horizon Ensemble Forecaster for NextOmni Stock.

Implements market-state conditional model weighting between Ridge linear regression
and non-linear HistGradientBoosting regressors. Dynamically shifts model allocations
conditioned on the prevailing volatility-trend regime:
- BULL_TREND: Overweights non-linear gradient boosting for momentum capture.
- EUPHORIC_MOMENTUM: Balanced growth weighting with volatility dampening.
- DISTRIBUTION: Overweights regularized linear model to avoid false breakout overfitting.
- PANIC_CRISIS: Heavily overweights regularized linear shrinkage to protect capital.
"""

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.models.base_model import BaseForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.security.audit import sign_model_artifact, verify_model_artifact
from src.security.validators import SecurityValidationError, validate_model_filepath


DEFAULT_REGIME_WEIGHTS: Dict[str, Tuple[float, float]] = {
    # (w_linear, w_gradient_boosting)
    "BULL_TREND": (0.30, 0.70),
    "EUPHORIC_MOMENTUM": (0.40, 0.60),
    "DISTRIBUTION": (0.60, 0.40),
    "PANIC_CRISIS": (0.80, 0.20),
    "DEFAULT": (0.50, 0.50),
}


class RegimeAdaptiveForecaster(BaseForecaster):
    """Regime-conditional ensemble blending Ridge and HistGB models adaptively."""

    def __init__(
        self,
        linear_forecaster: Optional[LinearRegressionForecaster] = None,
        gb_forecaster: Optional[GradientBoostingForecaster] = None,
        regime_weights: Optional[Dict[str, Tuple[float, float]]] = None,
        model_version: str = "1.0.0",
    ):
        super().__init__(model_version=model_version)
        self.linear_model = linear_forecaster or LinearRegressionForecaster(model_version=model_version)
        self.gb_model = gb_forecaster or GradientBoostingForecaster(model_version=model_version)
        merged_weights: Dict[str, Tuple[float, float]] = dict(DEFAULT_REGIME_WEIGHTS)
        if regime_weights is not None:
            for reg_name, pair in regime_weights.items():
                if len(pair) != 2:
                    raise ValueError(f"Regime weights for '{reg_name}' must be a 2-tuple, got {pair}.")
                if isinstance(pair[0], bool) or isinstance(pair[1], bool):
                    raise ValueError(
                        f"Regime weights for '{reg_name}' must be finite, non-negative numbers (not bool), got {pair}."
                    )
                w0, w1 = float(pair[0]), float(pair[1])
                if not (math.isfinite(w0) and math.isfinite(w1)) or w0 < 0.0 or w1 < 0.0 or (w0 + w1) <= 0.0:
                    raise ValueError(
                        f"Regime weights for '{reg_name}' must be finite, non-negative, and sum to > 0, got {pair}."
                    )
                w_sum = w0 + w1
                merged_weights[reg_name] = (w0 / w_sum, w1 / w_sum)
        self.regime_weights = merged_weights
        self.last_detected_regime: str = "DEFAULT"
        self.last_active_weights: Tuple[float, float] = self.regime_weights["DEFAULT"]
        self.residual_std_: float = 0.015

    @property
    def model_name(self) -> str:
        return "RegimeAdaptiveEnsemble(Ridge+HistGB)"

    def classify_regime(self, X: Union[np.ndarray, pd.DataFrame, pd.Series]) -> str:
        """Classify prevailing market regime from feature vectors.

        Uses price_to_sma_20 (trend direction) and vol_regime_ratio (volatility state).
        Falls back to 'DEFAULT' if named feature columns are not accessible.
        """
        if isinstance(X, pd.DataFrame):
            if X.empty:
                return "DEFAULT"
            row = X.iloc[-1]
        elif isinstance(X, pd.Series):
            row = X
        else:
            return "DEFAULT"

        has_trend = "price_to_sma_20" in row.index
        has_vol = "vol_regime_ratio" in row.index

        if not (has_trend and has_vol):
            return "DEFAULT"

        try:
            trend_val = float(row["price_to_sma_20"])
            vol_val = float(row["vol_regime_ratio"])
        except (ValueError, TypeError):
            return "DEFAULT"

        if not (math.isfinite(trend_val) and math.isfinite(vol_val)):
            return "DEFAULT"

        is_bullish = trend_val >= 1.0
        is_high_vol = vol_val > 1.15

        if is_bullish and not is_high_vol:
            return "BULL_TREND"
        elif is_bullish and is_high_vol:
            return "EUPHORIC_MOMENTUM"
        elif not is_bullish and not is_high_vol:
            return "DISTRIBUTION"
        else:
            return "PANIC_CRISIS"

    def _resolve_row_weights(
        self, X_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, str, Tuple[float, float]]:
        """Compute per-row (w_linear, w_gb) strictly from each row's own features (zero batch lookahead)."""
        n = len(X_df)
        default_w = self.get_regime_weights("DEFAULT")
        if n == 0:
            return np.array([], dtype=float), np.array([], dtype=float), "DEFAULT", default_w

        if "price_to_sma_20" not in X_df.columns or "vol_regime_ratio" not in X_df.columns:
            w_lin_arr = np.full(n, default_w[0], dtype=float)
            w_gb_arr = np.full(n, default_w[1], dtype=float)
            return w_lin_arr, w_gb_arr, "DEFAULT", default_w

        trend_vals = pd.to_numeric(X_df["price_to_sma_20"], errors="coerce").to_numpy(dtype=float)
        vol_vals = pd.to_numeric(X_df["vol_regime_ratio"], errors="coerce").to_numpy(dtype=float)

        w_lin_arr = np.empty(n, dtype=float)
        w_gb_arr = np.empty(n, dtype=float)
        last_regime = "DEFAULT"

        for i in range(n):
            t_val = trend_vals[i]
            v_val = vol_vals[i]
            if not (math.isfinite(t_val) and math.isfinite(v_val)):
                reg = "DEFAULT"
            elif t_val >= 1.0 and v_val <= 1.15:
                reg = "BULL_TREND"
            elif t_val >= 1.0 and v_val > 1.15:
                reg = "EUPHORIC_MOMENTUM"
            elif t_val < 1.0 and v_val <= 1.15:
                reg = "DISTRIBUTION"
            else:
                reg = "PANIC_CRISIS"
            wl, wg = self.get_regime_weights(reg)
            w_lin_arr[i] = wl
            w_gb_arr[i] = wg
            last_regime = reg

        last_weights = (float(w_lin_arr[-1]), float(w_gb_arr[-1]))
        return w_lin_arr, w_gb_arr, last_regime, last_weights

    def get_regime_weights(self, regime: str) -> Tuple[float, float]:
        """Retrieve (w_linear, w_gb) for the given regime."""
        return self.regime_weights.get(regime, self.regime_weights["DEFAULT"])

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_target_price: Union[np.ndarray, pd.Series],
        p_origin: Union[float, np.ndarray, pd.Series],
        fit_quantiles: bool = True,
        **kwargs: Any,
    ) -> "RegimeAdaptiveForecaster":
        """Fit constituent Ridge and HistGradientBoosting submodels on full training set."""
        X_df = pd.DataFrame(X).copy().reset_index(drop=True)
        y_arr = np.asarray(y_target_price, dtype=float).ravel()
        p_raw = np.asarray(p_origin, dtype=float)
        n = len(X_df)
        if n == 0:
            raise ValueError("Cannot fit RegimeAdaptiveForecaster on an empty dataset.")
        if p_raw.ndim == 0:
            p_arr = np.full(n, float(p_raw), dtype=float)
        else:
            p_arr = p_raw.ravel()
        if len(y_arr) != n or len(p_arr) != n:
            raise ValueError(
                f"Mismatched lengths in fit(): len(X)={n}, len(y)={len(y_arr)}, len(p_origin)={len(p_arr)}."
            )

        valid_rows = np.isfinite(y_arr) & np.isfinite(p_arr) & (p_arr > 0.0)
        if not np.all(valid_rows):
            X_df = X_df.loc[valid_rows].reset_index(drop=True)
            y_arr = y_arr[valid_rows]
            p_arr = p_arr[valid_rows]
            n = len(X_df)
        if n == 0:
            raise ValueError("No valid finite training observations with positive p_origin.")

        self.linear_model.fit(X_df, y_arr, p_arr)
        self.gb_model.fit(X_df, y_arr, p_arr, fit_quantiles=fit_quantiles)

        w_lin_arr, w_gb_arr, last_regime, last_weights = self._resolve_row_weights(X_df)
        self.last_detected_regime = last_regime
        self.last_active_weights = last_weights

        pred_full = (
            w_lin_arr * self.linear_model.predict(X_df, p_arr)
            + w_gb_arr * self.gb_model.predict(X_df, p_arr)
        )
        target_ret = (y_arr - p_arr) / np.maximum(p_arr, 1e-6)
        pred_ret = (pred_full - p_arr) / np.maximum(p_arr, 1e-6)
        res = target_ret - pred_ret
        finite_res = res[np.isfinite(res)]
        self.residual_std_ = max(float(np.std(finite_res)), 1e-4) if len(finite_res) > 1 else 0.015

        self._fitted = True
        return self

    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[float, np.ndarray, pd.Series],
    ) -> np.ndarray:
        """Generate point forecasts with per-row dynamic regime-adaptive weighting."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict.")

        X_df = pd.DataFrame(X).copy()
        pred_lin = self.linear_model.predict(X_df, p_origin)
        pred_gb = self.gb_model.predict(X_df, p_origin)

        # Classify regime strictly per observation row (zero batch lookahead)
        w_lin_arr, w_gb_arr, last_regime, last_weights = self._resolve_row_weights(X_df)
        self.last_detected_regime = last_regime
        self.last_active_weights = last_weights

        return np.maximum(0.01, (w_lin_arr * pred_lin) + (w_gb_arr * pred_gb))

    def predict_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[float, np.ndarray, pd.Series],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate prediction intervals with per-row dynamic regime-adaptive blending."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict_interval.")

        X_df = pd.DataFrame(X).copy()
        p_lin, low_lin, up_lin = self.linear_model.predict_interval(X_df, p_origin, confidence_level=confidence_level)
        p_gb, low_gb, up_gb = self.gb_model.predict_interval(X_df, p_origin, confidence_level=confidence_level)

        w_lin_arr, w_gb_arr, last_regime, last_weights = self._resolve_row_weights(X_df)
        self.last_detected_regime = last_regime
        self.last_active_weights = last_weights

        p_blend = np.maximum(0.01, (w_lin_arr * p_lin) + (w_gb_arr * p_gb))
        low_blend = np.minimum(p_blend, np.maximum(0.01, (w_lin_arr * low_lin) + (w_gb_arr * low_gb)))
        up_blend = np.maximum(p_blend, (w_lin_arr * up_lin) + (w_gb_arr * up_gb))
        return p_blend, low_blend, up_blend

    def get_feature_importances(self) -> Dict[str, float]:
        """Combine feature signals across submodels according to last active regime weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling get_feature_importances.")
        w_lin, w_gb = self.last_active_weights
        lin_imp = self.linear_model.get_coefficients()
        gb_imp = self.gb_model.get_feature_importances()

        sum_lin = sum(abs(v) for v in lin_imp.values()) or 1.0
        norm_lin = {k: abs(v) / sum_lin for k, v in lin_imp.items()}

        combined = {}
        all_keys = set(norm_lin.keys()) | set(gb_imp.keys())
        for k in all_keys:
            v_lin = norm_lin.get(k, 0.0)
            v_gb = gb_imp.get(k, 0.0)
            combined[k] = round((w_lin * v_lin) + (w_gb * v_gb), 6)
        return combined


    def explain_forecast(
        self,
        X_sample: Union[pd.DataFrame, pd.Series, np.ndarray],
    ) -> Dict[str, float]:
        """Explain forecast via regime-weighted combination of constituent model attributions."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before explain_forecast.")

        regime = self.classify_regime(X_sample)
        w_lin, w_gb = self.get_regime_weights(regime)

        X_for_submodels = X_sample.to_frame().T if isinstance(X_sample, pd.Series) else X_sample
        lin_attr = self.linear_model.explain_forecast(X_for_submodels)
        gb_attr = self.gb_model.explain_forecast(X_for_submodels)

        all_keys = set(lin_attr.keys()).union(set(gb_attr.keys()))
        blended_attr: Dict[str, float] = {}

        for k in all_keys:
            v_lin = lin_attr.get(k, 0.0)
            v_gb = gb_attr.get(k, 0.0)
            blended_attr[k] = round((w_lin * v_lin) + (w_gb * v_gb), 6)

        return blended_attr

    def save(
        self,
        filepath: Union[str, Path],
        sign: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Persist regime adaptive model with path-traversal guard and optional cryptographic HMAC signature."""
        target_path = validate_model_filepath(filepath, base_dir=base_dir)

        payload = {
            "linear_model": self.linear_model,
            "gb_model": self.gb_model,
            "regime_weights": self.regime_weights,
            "last_detected_regime": self.last_detected_regime,
            "last_active_weights": self.last_active_weights,
            "residual_std": getattr(self, "residual_std_", 0.015),
            "model_version": self.model_version,
            "_fitted": self._fitted,
        }
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, target_path)

        if sign:
            sign_model_artifact(target_path)

        return target_path

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        verify_signature: bool = True,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> "RegimeAdaptiveForecaster":
        """Load regime adaptive model ensuring path-traversal and cryptographic signature integrity."""
        target_path = validate_model_filepath(filepath, base_dir=base_dir)

        if not target_path.is_file():
            raise FileNotFoundError(f"Model file not found: {target_path}")

        if verify_signature:
            if not verify_model_artifact(target_path):
                raise SecurityValidationError(
                    f"Cryptographic signature check failed or missing .sig for {target_path}"
                )

        payload = joblib.load(target_path)
        if (
            not isinstance(payload, dict)
            or not {"linear_model", "gb_model"}.issubset(payload)
            or payload["linear_model"] is None
            or payload["gb_model"] is None
        ):
            raise ValueError(f"Invalid or corrupted RegimeAdaptiveForecaster artifact: {target_path}")
        instance = cls(
            linear_forecaster=payload.get("linear_model"),
            gb_forecaster=payload.get("gb_model"),
            regime_weights=payload.get("regime_weights"),
            model_version=payload.get("model_version", "1.0.0"),
        )
        instance.last_detected_regime = payload.get("last_detected_regime", "DEFAULT")
        instance.last_active_weights = payload.get("last_active_weights", (0.5, 0.5))
        instance.residual_std_ = float(payload.get("residual_std", 0.015))
        instance._fitted = payload.get("_fitted", True)
        return instance
