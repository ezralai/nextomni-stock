"""Out-of-Fold Stacking Meta-Learner (Super Learner) for NextOmni Stock.

Implements the Super Learner / Stacking Regressor framework (Breiman 1996; van der Laan et al. 2007):
- Generates leak-free out-of-fold temporal cross-validated predictions across constituent base models.
- Solves constrained non-negative quadratic optimization to find optimal convex meta-weights (beta_m >= 0, sum(beta_m) = 1).
- Asymptotically guaranteed to perform as well as or strictly better than any individual base model.
"""

import numbers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.models.base_model import BaseForecaster
from src.models.gb_model import GradientBoostingForecaster
from src.models.linear_model import LinearRegressionForecaster
from src.security.audit import sign_model_artifact, verify_model_artifact
from src.security.validators import SecurityValidationError, validate_model_filepath


class StackingForecaster(BaseForecaster):
    """Out-of-fold stacking meta-learner with constrained non-negative convex optimization."""

    def __init__(
        self,
        linear_forecaster: Optional[LinearRegressionForecaster] = None,
        gb_forecaster: Optional[GradientBoostingForecaster] = None,
        n_splits: int = 4,
        min_fold_size: int = 30,
        purge_gap: int = 0,
        model_version: str = "1.0.0",
    ):
        super().__init__(model_version=model_version)
        self.linear_model = linear_forecaster or LinearRegressionForecaster(model_version=model_version)
        self.gb_model = gb_forecaster or GradientBoostingForecaster(model_version=model_version)
        if isinstance(n_splits, bool) or not isinstance(n_splits, numbers.Integral) or int(n_splits) < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}.")
        if isinstance(min_fold_size, bool) or not isinstance(min_fold_size, numbers.Integral) or int(min_fold_size) < 1:
            raise ValueError(f"min_fold_size must be >= 1, got {min_fold_size}.")
        if isinstance(purge_gap, bool) or not isinstance(purge_gap, numbers.Integral) or int(purge_gap) < 0:
            raise ValueError(f"purge_gap must be >= 0, got {purge_gap}.")
        self.n_splits = int(n_splits)
        self.min_fold_size = int(min_fold_size)
        self.purge_gap = int(purge_gap)
        self.weights: Tuple[float, float] = (0.50, 0.50)
        self.oof_rmse: Optional[float] = None
        self.residual_std_: float = 0.015

    def _clone_base_learners(self) -> Tuple[LinearRegressionForecaster, GradientBoostingForecaster]:
        """Instantiate fresh base learners with identical hyperparameters to parent models."""
        fold_lin = LinearRegressionForecaster(
            alpha=self.linear_model.alpha,
            model_version=self.model_version,
        )
        fold_gb = GradientBoostingForecaster(
            max_depth=self.gb_model.max_depth,
            min_samples_leaf=self.gb_model.min_samples_leaf,
            l2_regularization=self.gb_model.l2_regularization,
            max_iter=self.gb_model.max_iter,
            random_state=self.gb_model.random_state,
            model_version=self.model_version,
        )
        return fold_lin, fold_gb

    @property
    def model_name(self) -> str:
        w_lin, w_gb = self.weights
        return f"StackingMetaLearner(Ridge:{w_lin:.2f}+HistGB:{w_gb:.2f})"

    def _optimize_meta_weights(
        self,
        Z_oof: np.ndarray,
        y_oof: np.ndarray,
    ) -> Tuple[float, float]:
        """Solve non-negative constrained convex optimization for optimal meta-weights.

        min_{beta} || y_oof - Z_oof @ beta ||_2^2
        s.t. beta_m >= 0, sum(beta_m) == 1.
        """
        valid_mask = np.all(np.isfinite(Z_oof), axis=1) & np.isfinite(y_oof)
        if not np.any(valid_mask):
            return 0.50, 0.50
        Z_clean = Z_oof[valid_mask]
        y_clean = y_oof[valid_mask]

        def objective(w: np.ndarray) -> float:
            pred = Z_clean @ w
            return float(np.sum((y_clean - pred) ** 2))

        init_weights = np.array([0.50, 0.50], dtype=float)
        bounds = [(0.0, 1.0), (0.0, 1.0)]
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        res = minimize(
            objective,
            init_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )

        if res.success and np.all(np.isfinite(res.x)):
            w = np.clip(res.x, 0.0, 1.0)
            total = np.sum(w)
            if total > 0:
                w /= total
                return round(float(w[0]), 4), round(float(w[1]), 4)

        return 0.50, 0.50

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_target_price: Union[np.ndarray, pd.Series],
        p_origin: Union[float, np.ndarray, pd.Series],
        fit_quantiles: bool = True,
        purge_gap: Optional[int] = None,
        **kwargs: Any,
    ) -> "StackingForecaster":
        """Generate purged out-of-fold temporal CV matrix, optimize meta-weights, and fit base models."""
        X_df = pd.DataFrame(X).copy().reset_index(drop=True)
        y_arr = np.asarray(y_target_price, dtype=float).ravel()
        p_raw = np.asarray(p_origin, dtype=float)
        n = len(X_df)
        if n == 0:
            raise ValueError("Cannot fit StackingForecaster on an empty dataset.")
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

        # Convert price target to percentage returns
        target_returns = (y_arr - p_arr) / np.maximum(p_arr, 1e-6)

        if purge_gap is not None and (
            isinstance(purge_gap, bool) or not isinstance(purge_gap, numbers.Integral) or int(purge_gap) < 0
        ):
            raise ValueError(f"purge_gap must be >= 0, got {purge_gap}.")
        eff_purge = self.purge_gap if purge_gap is None else int(purge_gap)
        first_val_idx = self.min_fold_size + eff_purge

        # Generate leak-free purged out-of-fold predictions using chronological expanding folds
        if n >= 60 and n > first_val_idx and self.n_splits >= 2:
            step = max(1, (n - first_val_idx) // self.n_splits)
            z_oof_list: List[np.ndarray] = []
            y_oof_list: List[np.ndarray] = []

            for i in range(self.n_splits):
                val_start = first_val_idx + i * step
                purged_train_end = val_start - eff_purge
                val_end = min(n, val_start + step if i < self.n_splits - 1 else n)

                if val_end <= val_start or purged_train_end < 10:
                    break

                # Temporary base models cloned with exact configured hyperparameters
                fold_lin, fold_gb = self._clone_base_learners()

                fold_lin.fit(X_df.iloc[:purged_train_end], y_arr[:purged_train_end], p_arr[:purged_train_end])
                fold_gb.fit(
                    X_df.iloc[:purged_train_end],
                    y_arr[:purged_train_end],
                    p_arr[:purged_train_end],
                    fit_quantiles=False,
                )

                val_p = p_arr[val_start:val_end]
                pred_lin_p = fold_lin.predict(X_df.iloc[val_start:val_end], val_p)
                pred_gb_p = fold_gb.predict(X_df.iloc[val_start:val_end], val_p)

                # Convert out-of-fold predictions back to return space
                r_lin = (pred_lin_p - val_p) / np.maximum(val_p, 1e-6)
                r_gb = (pred_gb_p - val_p) / np.maximum(val_p, 1e-6)

                z_fold = np.column_stack([r_lin, r_gb])
                z_oof_list.append(z_fold)
                y_oof_list.append(target_returns[val_start:val_end])

            if z_oof_list:
                Z_oof = np.vstack(z_oof_list)
                y_oof = np.concatenate(y_oof_list)
                self.weights = self._optimize_meta_weights(Z_oof, y_oof)
                oof_preds = Z_oof @ np.array(self.weights)
                oof_res = y_oof - oof_preds
                self.oof_rmse = float(np.sqrt(np.mean(oof_res ** 2)))
                oof_residuals: Optional[np.ndarray] = oof_res
            else:
                self.weights = (0.50, 0.50)
                oof_residuals = None
        else:
            self.weights = (0.50, 0.50)
            oof_residuals = None

        # Fit submodels on 100% of the training dataset
        self.linear_model.fit(X_df, y_arr, p_arr)
        self.gb_model.fit(X_df, y_arr, p_arr, fit_quantiles=fit_quantiles)

        if oof_residuals is not None and len(oof_residuals) > 1:
            finite_oof = oof_residuals[np.isfinite(oof_residuals)]
            self.residual_std_ = max(float(np.std(finite_oof)), 1e-4) if len(finite_oof) > 1 else 0.015
        else:
            w_lin, w_gb = self.weights
            pred_full = w_lin * self.linear_model.predict(X_df, p_arr) + w_gb * self.gb_model.predict(X_df, p_arr)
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
        """Generate stacked point forecast using learned meta-weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict.")

        pred_lin = self.linear_model.predict(X, p_origin)
        pred_gb = self.gb_model.predict(X, p_origin)
        w_lin, w_gb = self.weights
        return np.maximum(0.01, (w_lin * pred_lin) + (w_gb * pred_gb))

    def predict_interval(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        p_origin: Union[float, np.ndarray, pd.Series],
        confidence_level: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate stacked prediction intervals using learned meta-weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict_interval.")

        p_lin, low_lin, up_lin = self.linear_model.predict_interval(X, p_origin, confidence_level=confidence_level)
        p_gb, low_gb, up_gb = self.gb_model.predict_interval(X, p_origin, confidence_level=confidence_level)
        w_lin, w_gb = self.weights

        p_blend = np.maximum(0.01, (w_lin * p_lin) + (w_gb * p_gb))
        low_blend = np.minimum(p_blend, np.maximum(0.01, (w_lin * low_lin) + (w_gb * low_gb)))
        up_blend = np.maximum(p_blend, (w_lin * up_lin) + (w_gb * up_gb))
        return p_blend, low_blend, up_blend

    def get_feature_importances(self) -> Dict[str, float]:
        """Combine quantitative feature signals across submodels according to learned meta-weights."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before calling get_feature_importances.")
        w_lin, w_gb = self.weights
        lin_imp = self.linear_model.get_coefficients()
        gb_imp = self.gb_model.get_feature_importances()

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
        """Combine submodel additive feature signal attributions weighted by meta-weights."""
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
        """Serialize stacked model with path traversal protection and HMAC-SHA256 signature."""
        path = validate_model_filepath(filepath, base_dir=base_dir)
        payload = {
            "model_version": self.model_version,
            "weights": self.weights,
            "oof_rmse": self.oof_rmse,
            "n_splits": self.n_splits,
            "min_fold_size": self.min_fold_size,
            "purge_gap": self.purge_gap,
            "residual_std": getattr(self, "residual_std_", 0.015),
            "linear_model": self.linear_model,
            "gb_model": self.gb_model,
            "is_fitted": self._fitted,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)
        sign_model_artifact(path)
        return path

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        base_dir: Optional[Union[str, Path]] = None,
    ) -> "StackingForecaster":
        """Deserialize stacked model after path-traversal and cryptographic HMAC-SHA256 verification."""
        path = validate_model_filepath(filepath, base_dir=base_dir)

        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        if not verify_model_artifact(path):
            raise SecurityValidationError(f"HMAC integrity verification failed for {path} — tampering detected!")

        payload = joblib.load(path)
        if (
            not isinstance(payload, dict)
            or not {"linear_model", "gb_model", "weights"}.issubset(payload)
            or payload["linear_model"] is None
            or payload["gb_model"] is None
        ):
            raise ValueError(f"Invalid or corrupted StackingForecaster artifact: {path}")
        instance = cls(
            linear_forecaster=payload.get("linear_model"),
            gb_forecaster=payload.get("gb_model"),
            n_splits=payload.get("n_splits", 4),
            min_fold_size=payload.get("min_fold_size", 30),
            purge_gap=payload.get("purge_gap", 0),
            model_version=payload.get("model_version", "1.0.0"),
        )
        instance.weights = payload.get("weights", (0.50, 0.50))
        instance.oof_rmse = payload.get("oof_rmse")
        instance.residual_std_ = float(payload.get("residual_std", 0.015))
        instance._fitted = payload.get("is_fitted", False)
        return instance
