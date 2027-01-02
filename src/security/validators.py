"""Security and input validation contracts for NextOmni Stock.

Implements strict allowlist verification, regex checks, and path traversal
guards across data ingestion, model persistence, and CLI commands.
"""

from datetime import datetime
import numbers
from pathlib import Path
import re
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.config import SUPPORTED_EXCHANGES

SUPPORTED_MODEL_FAMILIES = {"linear", "gradient_boosting", "baseline", "ensemble", "adaptive_ensemble", "stacking"}


# Ticker pattern: 1 to 6 alphanumeric characters, optional exchange suffix (e.g. .KL)
TICKER_REGEX = re.compile(r"^[A-Z0-9]{1,6}(\.[A-Z]{2})?$")
ISO_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SecurityValidationError(ValueError):
    """Raised when an input fails security or contract validation."""
    pass


def validate_ticker(ticker: str) -> str:
    """Validate and normalize a stock ticker against strict security patterns.

    Args:
        ticker: Stock symbol (e.g., 'JPM', '1155.KL').

    Returns:
        Cleaned, uppercase ticker string.

    Raises:
        SecurityValidationError: If the ticker contains illegal characters or path elements.
    """
    if not ticker or not isinstance(ticker, str):
        raise SecurityValidationError("Ticker must be a non-empty string.")

    cleaned = ticker.strip().upper()
    if not TICKER_REGEX.match(cleaned):
        raise SecurityValidationError(
            f"Invalid ticker format '{ticker}'. Must match pattern: ^[A-Z0-9]{{1,6}}(\\.[A-Z]{{2}})?$"
        )

    # Explicitly reject directory traversal sequences
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise SecurityValidationError(f"Path traversal sequence detected in ticker: {ticker}")

    return cleaned


def validate_exchange(exchange: str) -> str:
    """Validate exchange Market Identifier Code (MIC) against supported allowlist.

    Args:
        exchange: Exchange MIC ('XNYS', 'XKLS').

    Returns:
        Uppercase exchange code.

    Raises:
        SecurityValidationError: If exchange is not in SUPPORTED_EXCHANGES.
    """
    if not exchange or not isinstance(exchange, str):
        raise SecurityValidationError("Exchange must be a non-empty string.")

    cleaned = exchange.strip().upper()
    if cleaned not in SUPPORTED_EXCHANGES:
        raise SecurityValidationError(
            f"Unsupported exchange '{exchange}'. Must be one of {list(SUPPORTED_EXCHANGES.keys())}"
        )

    return cleaned


def validate_session_date(date_str: str) -> str:
    """Validate that a date string matches strict ISO 8601 YYYY-MM-DD format and is a valid calendar date.

    Args:
        date_str: Date string to validate.

    Returns:
        Standardized date string.

    Raises:
        SecurityValidationError: If date is malformed or invalid.
    """
    if not date_str or not isinstance(date_str, str):
        raise SecurityValidationError("Date string must be non-empty.")

    cleaned = date_str.strip()
    if not ISO_DATE_REGEX.match(cleaned):
        raise SecurityValidationError(f"Invalid date format '{date_str}'. Expected format YYYY-MM-DD.")

    try:
        dt = datetime.strptime(cleaned, "%Y-%m-%d")
        return dt.strftime("%Y-%m-%d")
    except ValueError as e:
        raise SecurityValidationError(f"Invalid calendar date '{date_str}': {str(e)}")


def sanitize_path_component(name: str) -> str:
    """Sanitize a string for safe use in file system directory or filename creation.

    Replaces non-alphanumeric characters with underscores and strips path traversal.
    """
    if not name or not isinstance(name, str):
        raise SecurityValidationError("Path component must be a non-empty string.")

    # Remove any directory separators
    clean = re.sub(r"[/\\]", "", name.strip())
    # Remove leading dots or directory traversal
    clean = clean.replace("..", "").replace(".", "_")
    # Replace non-alphanumeric characters with underscores
    clean = re.sub(r"[^A-Za-z0-9_]", "_", clean)
    if not clean:
        raise SecurityValidationError(f"Component '{name}' reduced to empty string after sanitization.")
    return clean


def assert_safe_model_path(target_path: Path, base_dir: Path) -> Path:
    """Assert that target_path resolves strictly within base_dir, guarding against path traversal.

    Args:
        target_path: Proposed destination path.
        base_dir: Approved parent directory boundary.

    Returns:
        Resolved target Path.

    Raises:
        SecurityValidationError: If target_path escapes base_dir.
    """
    if "\x00" in str(target_path) or "\x00" in str(base_dir):
        raise SecurityValidationError("Invalid path: null byte detected.")
    resolved_target = target_path.resolve()
    resolved_base = base_dir.resolve()

    try:
        resolved_target.relative_to(resolved_base)
    except ValueError:
        raise SecurityValidationError(
            f"Path traversal security violation: Target path '{resolved_target}' escapes base directory '{resolved_base}'."
        )

    return resolved_target


def validate_model_filepath(
    filepath: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Validate a model artifact filepath against explicit path-traversal segments and optional base_dir."""
    if not isinstance(filepath, (str, Path)):
        raise SecurityValidationError(
            f"Invalid filepath type: expected str or Path, got {type(filepath).__name__}."
        )
    raw_str = str(filepath)
    if not raw_str.strip() or "\x00" in raw_str:
        raise SecurityValidationError("Invalid filepath: empty path or null byte detected.")
    raw_path = Path(filepath)
    if ".." in raw_path.parts:
        raise SecurityValidationError(
            f"Path traversal security violation: '..' component detected in model path '{filepath}'."
        )
    if base_dir is not None:
        return assert_safe_model_path(raw_path, Path(base_dir))
    return raw_path.resolve()


def validate_model_family(model: str) -> str:
    """Validate model family choice against approved allowlist."""
    if not model or not isinstance(model, str):
        raise SecurityValidationError("Model family must be a non-empty string.")

    cleaned = model.strip().lower()
    if cleaned not in SUPPORTED_MODEL_FAMILIES:
        raise SecurityValidationError(
            f"Unsupported model family '{model}'. Must be one of {sorted(list(SUPPORTED_MODEL_FAMILIES))}"
        )
    return cleaned


def assert_finite_number(val: float, field_name: str = "Value") -> float:
    """Validate that a numeric value is a valid finite float (rejecting bool, NaN, Inf, -Inf)."""
    import math
    if isinstance(val, bool):
        raise SecurityValidationError(f"{field_name} must be a numeric float, not bool.")
    try:
        f_val = float(val)
    except (TypeError, ValueError):
        raise SecurityValidationError(f"{field_name} must be a valid float, got {type(val)}: {val}")

    if not math.isfinite(f_val):
        raise SecurityValidationError(f"{field_name} must be finite (got {val}).")

    return f_val


API_KEY_REGEX = re.compile(r"^[A-Za-z0-9_\-\.]{8,128}$")


def validate_api_key(key: Optional[str]) -> Optional[str]:
    """Validate external API key against strict alphanumeric allowlist.

    Guards against command injection, shell metacharacters, and malformed secrets.

    Args:
        key: Raw API key from environment or config.

    Returns:
        Sanitized API key string, or None if key is absent.

    Raises:
        SecurityValidationError: If key contains illegal characters or abnormal lengths.
    """
    if key is None:
        return None
    if not isinstance(key, str):
        raise SecurityValidationError("API key must be a string or None.")
    if "\x00" in key or "\n" in key or "\r" in key:
        raise SecurityValidationError("Control characters detected in API key.")

    cleaned = key.strip()
    if not cleaned:
        return None

    if not API_KEY_REGEX.match(cleaned):
        raise SecurityValidationError(
            "Invalid API key format. Must be 8-128 alphanumeric characters, dots, underscores, or hyphens."
        )

    return cleaned


def mask_secret(secret: Optional[str], visible_chars: int = 4) -> str:
    """Mask a secret token for safe logging and UI display.

    Example: 'twelve_data_secret_key_12345' -> 'twel*********************2345'
    """
    if isinstance(visible_chars, bool) or not isinstance(visible_chars, numbers.Integral):
        raise ValueError(f"visible_chars must be an integer >= 0, got {visible_chars!r}.")
    visible_chars = int(visible_chars)
    if visible_chars < 0:
        raise ValueError(f"visible_chars must be >= 0, got {visible_chars}.")
    if not secret:
        return ""
    clean = str(secret).strip()
    if visible_chars == 0 or len(clean) <= visible_chars * 2:
        return "*" * len(clean)
    masked_middle = "*" * (len(clean) - visible_chars * 2)
    return f"{clean[:visible_chars]}{masked_middle}{clean[-visible_chars:]}"


def validate_ohlc_integrity(
    df: pd.DataFrame, drop_invalid: bool = True
) -> Tuple[pd.DataFrame, int]:
    """Validate and sanitize OHLCV market data bars for mathematical and physical integrity.

    Verifies:
    1. Mandatory column existence ('open', 'high', 'low', 'close').
    2. Positive prices: open > 0, high > 0, low > 0, close > 0 (and adj_close > 0 if present).
    3. Non-negative volume: volume >= 0 (if present).
    4. Mathematical envelope:
       - high >= low
       - high >= open * (1 - 1e-5)
       - high >= close * (1 - 1e-5)
       - low <= open * (1 + 1e-5)
       - low <= close * (1 + 1e-5)
    5. Finite numbers (no NaN or Inf in price columns).

    Args:
        df: DataFrame containing at least ['open', 'high', 'low', 'close'] columns.
        drop_invalid: If True, filters out invalid rows and returns (cleaned_df, dropped_count).
                     If False, raises SecurityValidationError on the first invalid row.

    Returns:
        Tuple of (sanitized_df, dropped_count).

    Raises:
        SecurityValidationError: If required columns are missing, or drop_invalid=False and violations exist.
    """
    if df.empty:
        return df.copy(), 0

    required_cols = {"open", "high", "low", "close"}
    missing = required_cols - set(df.columns)
    if missing:
        raise SecurityValidationError(f"Missing required OHLC columns: {sorted(list(missing))}")

    eps = 1e-5
    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")

    valid_mask = (
        np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(l)
        & np.isfinite(c)
        & (o > 0)
        & (h > 0)
        & (l > 0)
        & (c > 0)
        & (h >= l)
        & (h >= o * (1.0 - eps))
        & (h >= c * (1.0 - eps))
        & (l <= o * (1.0 + eps))
        & (l <= c * (1.0 + eps))
    )

    if "volume" in df.columns:
        v = pd.to_numeric(df["volume"], errors="coerce")
        valid_mask &= np.isfinite(v) & (v >= 0)

    if "adj_close" in df.columns:
        ac = pd.to_numeric(df["adj_close"], errors="coerce")
        valid_mask &= np.isfinite(ac) & (ac > 0)

    invalid_count = int((~valid_mask).sum())
    if invalid_count > 0 and not drop_invalid:
        raise SecurityValidationError(f"OHLC integrity violation detected in {invalid_count} records.")

    cleaned_df = df[valid_mask].copy().reset_index(drop=True)
    return cleaned_df, invalid_count

