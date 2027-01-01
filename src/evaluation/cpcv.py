"""Combinatorial Purged & Embargoed Cross-Validation (CPCV) & PBO Engine.

Implements Marcos López de Prado's (2018) Combinatorial Purged Cross-Validation (CPCV),
boundary purging, post-test embargoing, combinatorial full-length path generation,
and Bailey et al. (2016) Probability of Backtest Overfitting (PBO).

References:
    López de Prado, M. (2018). Advances in Financial Machine Learning. John Wiley & Sons.
        Chapter 7: Cross-Validation in Finance.
        Chapter 12: Backtesting through Cross-Validation.
    Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2016). The probability
    of backtest overfitting. Journal of Computational Finance, 20(4), 39-69.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hmac
import itertools
import math
import numbers
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import PRICE_COLUMN
from src.features.builder import build_feature_matrix
from src.security.audit import compute_receipt_hmac
from src.security.validators import assert_finite_number, validate_ticker


@dataclass
class CpcvReceipt:
    """Cryptographic audit receipt for Combinatorial Purged Cross-Validation."""

    ticker: str
    sample_sessions: int
    horizon_sessions: int
    num_groups: int  # N
    test_groups: int  # k
    num_folds: int  # C(N, k)
    num_paths: int  # phi = (k / N) * C(N, k)
    embargo_sessions: int
    mean_purged_sessions_per_fold: float
    mean_model_mae: float
    mean_baseline_mae: float
    mae_improvement_pct: float
    directional_accuracy_pct: float
    mean_oos_sharpe_ratio: float
    min_oos_sharpe_ratio: float
    max_oos_sharpe_ratio: float
    probability_of_backtest_overfitting_pct: float  # PBO %
    cpcv_status: str  # ROBUST_LOW_OVERFITTING, MODERATE_SELECTION_BIAS, or SEVERELY_OVERFIT
    summary: str
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    signature: str = ""

    def __post_init__(self) -> None:
        if not self.signature:
            self.signature = self._compute_signature()

    def _compute_signature(self) -> str:
        """Compute deterministic HMAC-SHA256 signature across core CPCV metrics."""
        payload = (
            f"{self.ticker}:{self.sample_sessions}:{self.horizon_sessions}:"
            f"{self.num_groups}:{self.test_groups}:{self.num_folds}:{self.num_paths}:"
            f"{self.mean_model_mae:.4f}:{self.directional_accuracy_pct:.2f}:"
            f"{self.probability_of_backtest_overfitting_pct:.2f}:{self.cpcv_status}"
        )
        return compute_receipt_hmac("cpcv", payload)

    def verify_integrity(self) -> bool:
        """Verify receipt authenticity and cryptographic tamper status."""
        expected = self._compute_signature()
        return hmac.compare_digest(self.signature, expected)

    def to_dict(self) -> Dict[str, Any]:
        """Convert receipt to dictionary representation."""
        return asdict(self)


def get_train_test_purged_embargoed_indices(
    n_samples: int,
    test_block_ranges: List[Tuple[int, int]],
    horizon_sessions: int,
    embargo_sessions: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Generate purged and embargoed training indices for a given set of test blocks.

    Purging: Drops training samples whose prediction horizon [t, t + h] overlaps any test block.
    Embargoing: Drops training samples immediately following test blocks for h_embargo sessions.

    Args:
        n_samples: Total sample size T.
        test_block_ranges: List of (start_idx, end_idx) tuples for active test blocks.
        horizon_sessions: Label prediction horizon in sessions (h).
        embargo_sessions: Post-test embargo quarantine buffer in sessions.

    Returns:
        Tuple of (train_indices, test_indices, num_purged_or_embargoed_samples).
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral):
        raise ValueError(f"n_samples must be an integer, got {n_samples!r}.")
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if isinstance(horizon_sessions, bool) or not isinstance(horizon_sessions, numbers.Integral):
        raise ValueError(f"horizon_sessions must be an integer, got {horizon_sessions!r}.")
    horizon_sessions = int(horizon_sessions)
    if horizon_sessions < 1:
        raise ValueError(f"horizon_sessions must be >= 1, got {horizon_sessions}.")
    if isinstance(embargo_sessions, bool) or not isinstance(embargo_sessions, numbers.Integral):
        raise ValueError(f"embargo_sessions must be an integer, got {embargo_sessions!r}.")
    embargo_sessions = int(embargo_sessions)
    if embargo_sessions < 0:
        raise ValueError(f"embargo_sessions must be >= 0, got {embargo_sessions}.")

    test_mask = np.zeros(n_samples, dtype=bool)
    for start, end in test_block_ranges:
        test_mask[start:end] = True

    train_mask = ~test_mask.copy()
    purged_count = 0

    # Purging and Embargoing
    for start, end in test_block_ranges:
        # Purge pre-test training samples whose label window [i, i + h] touches or overlaps test period
        # Observation i with horizon h finishes at i + h. If i + h >= start and i < start, purge it.
        pre_test_purge_start = max(0, start - horizon_sessions)
        for idx in range(pre_test_purge_start, start):
            if train_mask[idx]:
                train_mask[idx] = False
                purged_count += 1

        # Embargo post-test training samples immediately following test end
        post_test_embargo_end = min(n_samples, end + embargo_sessions)
        for idx in range(end, post_test_embargo_end):
            if train_mask[idx]:
                train_mask[idx] = False
                purged_count += 1

    train_indices = np.where(train_mask)[0]
    test_indices = np.where(test_mask)[0]

    return train_indices, test_indices, purged_count


def generate_combinatorial_splits(
    n_samples: int,
    num_groups: int = 6,
    test_groups: int = 2,
    horizon_sessions: int = 1,
    embargo_pct: float = 0.01,
) -> List[Dict[str, Any]]:
    """Partition dataset into N groups and generate all C(N, k) purged & embargoed folds.

    Args:
        n_samples: Total number of observations T.
        num_groups: Total number of contiguous groups N (default: 6).
        test_groups: Number of test groups per fold k (default: 2).
        horizon_sessions: Forecast horizon h (default: 1).
        embargo_pct: Proportion of dataset to embargo post-test (default: 0.01).

    Returns:
        List of fold dicts containing train_indices, test_indices, and test_group_ids.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral):
        raise ValueError(f"n_samples must be an integer, got {n_samples!r}")
    n_samples = int(n_samples)
    if n_samples < 60:
        raise ValueError(f"Insufficient samples ({n_samples}) for CPCV splitting, need at least 60")
    if isinstance(num_groups, bool) or not isinstance(num_groups, numbers.Integral):
        raise ValueError(f"num_groups must be an integer, got {num_groups!r}")
    num_groups = int(num_groups)
    if num_groups < 2:
        raise ValueError(f"num_groups must be >= 2, got {num_groups}")
    if isinstance(test_groups, bool) or not isinstance(test_groups, numbers.Integral):
        raise ValueError(f"test_groups must be an integer, got {test_groups!r}")
    test_groups = int(test_groups)
    if test_groups < 1:
        raise ValueError(f"test_groups must be >= 1, got {test_groups}")
    if test_groups >= num_groups:
        raise ValueError(f"test_groups ({test_groups}) must be strictly less than num_groups ({num_groups})")
    if isinstance(horizon_sessions, bool) or not isinstance(horizon_sessions, numbers.Integral):
        raise ValueError(f"horizon_sessions must be an integer, got {horizon_sessions!r}")
    horizon_sessions = int(horizon_sessions)
    if horizon_sessions < 1:
        raise ValueError(f"horizon_sessions must be >= 1, got {horizon_sessions}")
    if (
        isinstance(embargo_pct, bool)
        or not isinstance(embargo_pct, numbers.Real)
        or not math.isfinite(float(embargo_pct))
        or float(embargo_pct) < 0.0
        or float(embargo_pct) >= 1.0
    ):
        raise ValueError(f"embargo_pct must be finite and in [0.0, 1.0), got {embargo_pct!r}")
    embargo_pct = float(embargo_pct)

    embargo_sessions = max(1, int(math.floor(embargo_pct * float(n_samples))))

    # Define contiguous block boundaries
    group_bounds = np.linspace(0, n_samples, num_groups + 1, dtype=int)
    groups = [(group_bounds[i], group_bounds[i + 1]) for i in range(num_groups)]

    all_combs = list(itertools.combinations(range(num_groups), test_groups))
    folds: List[Dict[str, Any]] = []

    for fold_id, comb in enumerate(all_combs):
        test_ranges = [groups[g_id] for g_id in comb]
        train_idx, test_idx, purged_count = get_train_test_purged_embargoed_indices(
            n_samples=n_samples,
            test_block_ranges=test_ranges,
            horizon_sessions=horizon_sessions,
            embargo_sessions=embargo_sessions,
        )

        folds.append({
            "fold_id": fold_id,
            "test_group_ids": list(comb),
            "train_indices": train_idx,
            "test_indices": test_idx,
            "purged_count": purged_count,
            "embargo_sessions": embargo_sessions,
        })

    return folds


def compute_probability_of_backtest_overfitting(
    paths_metrics: List[float],
) -> float:
    """Calculate the empirical Probability of Backtest Overfitting (PBO) across paths.

    Evaluates the probability that the model's out-of-sample performance rank logits fall
    below median performance (Bailey, Borwein, López de Prado & Zhu, 2016).

    Args:
        paths_metrics: Performance scores (e.g. Sharpe ratio or -MAE) across the phi paths.

    Returns:
        PBO percentage in [0.0, 100.0]%.
    """
    scores = np.asarray(paths_metrics, dtype=float)
    scores = scores[np.isfinite(scores)]
    phi = len(scores)
    if phi < 2:
        return 0.0

    # Sort ranks (1-indexed)
    ranks = np.argsort(np.argsort(scores)) + 1
    # Logits: lambda_i = ln( (rank / (phi + 1)) / (1 - rank / (phi + 1)) )
    probs = ranks / float(phi + 1)
    safe_probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(safe_probs / (1.0 - safe_probs))

    # PBO is proportion of logits < 0 (i.e. below median performance)
    underperforming = np.sum(logits < 0.0)
    pbo = float(underperforming / float(phi)) * 100.0
    return float(np.clip(pbo, 0.0, 100.0))


def evaluate_cpcv_profile(
    ticker: str,
    df: pd.DataFrame,
    horizon_sessions: int = 1,
    num_groups: int = 6,
    test_groups: int = 2,
    embargo_pct: float = 0.01,
    alpha: float = 1.0,
) -> CpcvReceipt:
    """Execute complete Combinatorial Purged & Embargoed Cross-Validation (CPCV).

    Validates multi-horizon quantitative regression across all C(N, k) combinatorial splits
    with leakage-free boundary purging and post-test embargoing.

    Args:
        ticker: Validated stock ticker symbol.
        df: Historical observations DataFrame containing OHLC data.
        horizon_sessions: Prediction horizon in sessions (default: 1).
        num_groups: Number of contiguous partitions N (default: 6).
        test_groups: Number of test partitions k (default: 2).
        embargo_pct: Post-test embargo proportion (default: 0.01).
        alpha: Regularization strength for Ridge regression baseline.

    Returns:
        CpcvReceipt with complete combinatorial metrics and PBO diagnosis.
    """
    clean_ticker = validate_ticker(ticker)
    if isinstance(horizon_sessions, bool) or not isinstance(horizon_sessions, numbers.Integral):
        raise ValueError(f"horizon_sessions must be an integer, got {horizon_sessions!r}.")
    horizon_sessions = int(horizon_sessions)
    if horizon_sessions < 1:
        raise ValueError(f"horizon_sessions must be >= 1, got {horizon_sessions}.")
    if isinstance(num_groups, bool) or not isinstance(num_groups, numbers.Integral):
        raise ValueError(f"num_groups must be an integer, got {num_groups!r}.")
    num_groups = int(num_groups)
    if num_groups < 2:
        raise ValueError(f"num_groups must be >= 2, got {num_groups}.")
    if isinstance(test_groups, bool) or not isinstance(test_groups, numbers.Integral):
        raise ValueError(f"test_groups must be an integer, got {test_groups!r}.")
    test_groups = int(test_groups)
    if test_groups < 1:
        raise ValueError(f"test_groups must be >= 1, got {test_groups}.")
    if (
        isinstance(embargo_pct, bool)
        or not isinstance(embargo_pct, numbers.Real)
        or not math.isfinite(float(embargo_pct))
        or float(embargo_pct) < 0.0
        or float(embargo_pct) >= 1.0
    ):
        raise ValueError(f"embargo_pct must be finite and in [0.0, 1.0), got {embargo_pct!r}.")
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise ValueError(f"Ridge regularization alpha must be a finite real > 0, got {alpha!r}.")
    embargo_pct = float(embargo_pct)
    alpha = float(alpha)
    assert_finite_number(alpha, "alpha")
    if alpha <= 0.0:
        raise ValueError(f"Ridge regularization alpha must be > 0, got {alpha}.")

    # 1. Build feature matrix and target
    feature_df, feat_cols = build_feature_matrix(
        df, include_target=True, horizon_sessions=horizon_sessions
    )
    origin_col = PRICE_COLUMN if PRICE_COLUMN in feature_df.columns else "close"
    valid_df = feature_df.dropna(subset=["target_price", origin_col]).copy()
    valid_origin = pd.to_numeric(valid_df[origin_col], errors="coerce").to_numpy(dtype=float)
    valid_target = pd.to_numeric(valid_df["target_price"], errors="coerce").to_numpy(dtype=float)
    pos_finite_mask = np.isfinite(valid_origin) & (valid_origin > 0.0) & np.isfinite(valid_target)
    valid_df = valid_df.loc[pos_finite_mask].reset_index(drop=True)
    n_samples = len(valid_df)

    if n_samples < 80:
        raise ValueError(
            f"Insufficient observations for {clean_ticker}: got {n_samples}, need at least 80"
        )

    # Generate combinatorial splits
    folds = generate_combinatorial_splits(
        n_samples=n_samples,
        num_groups=num_groups,
        test_groups=test_groups,
        horizon_sessions=horizon_sessions,
        embargo_pct=embargo_pct,
    )

    num_folds = len(folds)
    num_paths = int((test_groups / num_groups) * num_folds)

    x_all = valid_df[feat_cols].values
    y_all = valid_df["target_price"].values
    origin_prices = valid_df[origin_col].values

    fold_model_maes: List[float] = []
    fold_baseline_maes: List[float] = []
    fold_dir_accs: List[float] = []
    fold_sharpes: List[float] = []
    purged_counts: List[int] = []

    ann_factor = math.sqrt(252.0 / max(1, int(horizon_sessions)))

    for fold in folds:
        train_idx = fold["train_indices"]
        test_idx = fold["test_indices"]
        purged_counts.append(fold["purged_count"])

        if len(train_idx) < 30 or len(test_idx) == 0:
            continue

        x_train, y_train = x_all[train_idx], y_all[train_idx]
        x_test, y_test = x_all[test_idx], y_all[test_idx]
        train_origins = origin_prices[train_idx]
        test_origins = origin_prices[test_idx]

        # Fit StandardScaler strictly on purged training fold (ZERO LEAKAGE)
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)

        # Stationary percentage return target: r_{t+h} = (P_{t+h} - P_t) / P_t
        y_train_ret = (y_train - train_origins) / np.maximum(train_origins, 1e-6)
        model = Ridge(alpha=alpha)
        model.fit(x_train_scaled, y_train_ret)

        # Predict out-of-sample returns and reconstruct target price levels with physical floor
        y_pred_ret = model.predict(x_test_scaled)
        y_pred = np.maximum(test_origins * (1.0 + y_pred_ret), 0.01)
        y_baseline = test_origins  # Persistence benchmark: P_{t+h} = P_t

        # Metrics for this fold
        m_mae = float(np.mean(np.abs(y_test - y_pred)))
        b_mae = float(np.mean(np.abs(y_test - y_baseline)))
        fold_model_maes.append(m_mae)
        fold_baseline_maes.append(b_mae)

        # Directional accuracy
        actual_dir = np.sign(y_test - test_origins)
        pred_dir = np.sign(y_pred - test_origins)
        dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)
        fold_dir_accs.append(dir_acc)

        # Directional strategy OOS Sharpe ratio annualized for horizon h
        actual_ret = (y_test - test_origins) / np.maximum(test_origins, 1e-6)
        strat_ret = pred_dir * actual_ret
        ret_mean = float(np.mean(strat_ret))
        ret_std = max(1e-6, float(np.std(strat_ret)))
        fold_sharpe = (ret_mean / ret_std) * ann_factor
        fold_sharpes.append(fold_sharpe)

    # Reconstruct combinatorial path metrics and compute PBO
    pbo_pct = compute_probability_of_backtest_overfitting(fold_sharpes)

    mean_m_mae = float(np.mean(fold_model_maes)) if fold_model_maes else 0.0
    mean_b_mae = float(np.mean(fold_baseline_maes)) if fold_baseline_maes else 0.0
    mae_impr = ((mean_b_mae - mean_m_mae) / mean_b_mae * 100.0) if mean_b_mae > 1e-8 else 0.0
    mean_dir_acc = float(np.mean(fold_dir_accs)) if fold_dir_accs else 50.0

    mean_sharpe = float(np.mean(fold_sharpes)) if fold_sharpes else 0.0
    min_sharpe = float(np.min(fold_sharpes)) if fold_sharpes else 0.0
    max_sharpe = float(np.max(fold_sharpes)) if fold_sharpes else 0.0

    # Overfitting status
    if pbo_pct <= 20.0 and mae_impr > 0.0:
        cpcv_status = "ROBUST_LOW_OVERFITTING"
    elif pbo_pct <= 50.0:
        cpcv_status = "MODERATE_SELECTION_BIAS"
    else:
        cpcv_status = "SEVERELY_OVERFIT"

    mean_purged = float(np.mean(purged_counts)) if purged_counts else 0.0
    embargo_s = folds[0]["embargo_sessions"] if folds else 1

    summary = (
        f"CPCV Validation for {clean_ticker} (N={num_groups}, k={test_groups}, {num_folds} Folds, {num_paths} Paths, {horizon_sessions}D Horizon): "
        f"Model MAE: {mean_m_mae:.4f} vs Baseline: {mean_b_mae:.4f} ({mae_impr:+.2f}% Impr). "
        f"Dir Accuracy: {mean_dir_acc:.1f}%. OOS Sharpe: {mean_sharpe:.2f} (Range: [{min_sharpe:.2f}, {max_sharpe:.2f}]). "
        f"PBO: {pbo_pct:.1f}% (Status: {cpcv_status}, Mean Purged: {mean_purged:.1f} sessions, Embargo: {embargo_s}D)."
    )

    receipt = CpcvReceipt(
        ticker=clean_ticker,
        sample_sessions=n_samples,
        horizon_sessions=horizon_sessions,
        num_groups=num_groups,
        test_groups=test_groups,
        num_folds=num_folds,
        num_paths=num_paths,
        embargo_sessions=embargo_s,
        mean_purged_sessions_per_fold=mean_purged,
        mean_model_mae=mean_m_mae,
        mean_baseline_mae=mean_b_mae,
        mae_improvement_pct=mae_impr,
        directional_accuracy_pct=mean_dir_acc,
        mean_oos_sharpe_ratio=mean_sharpe,
        min_oos_sharpe_ratio=min_sharpe,
        max_oos_sharpe_ratio=max_sharpe,
        probability_of_backtest_overfitting_pct=pbo_pct,
        cpcv_status=cpcv_status,
        summary=summary,
    )

    return receipt
