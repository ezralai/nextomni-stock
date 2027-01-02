"""Cryptographic audit hashing and tamper-detection for NextOmni Stock.

Implements deterministic SHA-256 integrity digests across immutable predictions
and evaluation records to guarantee audit trail integrity at rest.
"""

import hashlib
import hmac
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.security.validators import SecurityValidationError, validate_model_filepath


PREDICTION_CORE_FIELDS = [
    "prediction_id",
    "ticker",
    "exchange",
    "forecast_origin_session",
    "origin_price",
    "horizon_type",
    "horizon_sessions",
    "target_session_date",
    "predicted_price",
    "model_name",
    "model_version",
]

EVALUATION_CORE_FIELDS = [
    "prediction_id",
    "actual_price",
    "actual_source",
    "absolute_error",
    "percentage_error",
    "direction_correct",
]


def _canonicalize_value(val: Any) -> Any:
    """Normalize values for deterministic hashing across platforms."""
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, Integral):
        return str(int(val))
    if isinstance(val, Real):
        f = float(val)
        if not math.isfinite(f):
            return "NON_FINITE"
        # Normalize -0.0 (and values rounding to -0.000000) to +0.000000
        if abs(f) < 5e-7:
            f = 0.0
        return f"{f:.6f}"
    if val is None:
        return ""
    return str(val).strip()


def compute_prediction_audit_hash(pred: Dict[str, Any]) -> str:
    """Compute a canonical SHA-256 audit digest for an immutable prediction record.

    Args:
        pred: Dictionary containing prediction fields.

    Returns:
        Hex-encoded SHA-256 digest.
    """
    canonical_items = [
        f"{field}:{_canonicalize_value(pred.get(field))}"
        for field in PREDICTION_CORE_FIELDS
    ]
    canonical_payload = "|".join(canonical_items).encode("utf-8")
    return hashlib.sha256(canonical_payload).hexdigest()


def compute_evaluation_audit_hash(eval_entry: Dict[str, Any]) -> str:
    """Compute a canonical SHA-256 audit digest for an evaluation record.

    Args:
        eval_entry: Dictionary containing evaluation fields.

    Returns:
        Hex-encoded SHA-256 digest.
    """
    canonical_items = [
        f"{field}:{_canonicalize_value(eval_entry.get(field))}"
        for field in EVALUATION_CORE_FIELDS
    ]
    canonical_payload = "|".join(canonical_items).encode("utf-8")
    return hashlib.sha256(canonical_payload).hexdigest()


def verify_prediction_hash(pred: Dict[str, Any], expected_hash: str) -> bool:
    """Verify if a prediction's fields match its stored audit hash using constant-time comparison."""
    if not isinstance(expected_hash, str) or not expected_hash.strip():
        return False
    computed = compute_prediction_audit_hash(pred)
    return hmac.compare_digest(computed.lower(), expected_hash.strip().lower())


def verify_evaluation_hash(eval_entry: Dict[str, Any], expected_hash: str) -> bool:
    """Verify if an evaluation record matches its stored audit hash using constant-time comparison."""
    if not isinstance(expected_hash, str) or not expected_hash.strip():
        return False
    computed = compute_evaluation_audit_hash(eval_entry)
    return hmac.compare_digest(computed.lower(), expected_hash.strip().lower())


def generate_audit_manifest(records: List[Dict[str, Any]]) -> str:
    """Generate a cryptographic SHA-256 manifest signature for a collection of audit records.

    Used when exporting audit records to CSV or JSON for compliance verification.
    """
    hashes = []
    for r in records:
        if "predicted_price" in r:
            content_h = compute_prediction_audit_hash(r)
        elif "actual_price" in r:
            content_h = compute_evaluation_audit_hash(r)
        else:
            content_h = hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        stored_h = str(r.get("audit_hash") or "")
        hashes.append(f"{content_h}:{stored_h}" if stored_h else content_h)

    manifest_payload = "\n".join(hashes).encode("utf-8")
    return hashlib.sha256(manifest_payload).hexdigest()


def verify_audit_manifest(records: List[Dict[str, Any]], expected_manifest_hash: str) -> bool:
    """Verify whether an exported audit record collection matches its manifest signature."""
    if not isinstance(expected_manifest_hash, str) or not expected_manifest_hash.strip():
        return False
    computed = generate_audit_manifest(records)
    return hmac.compare_digest(computed.lower(), expected_manifest_hash.strip().lower())


def _resolve_hmac_secret(secret_key: Optional[str] = None) -> bytes:
    """Resolve HMAC signing key from explicit argument or NEXTOMNI_STOCK_HMAC_SECRET env var.

    Fails closed with SecurityValidationError if no secret is configured (zero hardcoded fallback).
    """
    if secret_key is not None and not isinstance(secret_key, str):
        raise SecurityValidationError(
            f"HMAC secret_key must be a string or None, got {type(secret_key).__name__}."
        )
    resolved = secret_key if secret_key is not None else os.getenv("NEXTOMNI_STOCK_HMAC_SECRET")
    if not resolved or not str(resolved).strip():
        raise SecurityValidationError(
            "NEXTOMNI_STOCK_HMAC_SECRET environment variable must be set "
            "(or pass secret_key explicitly) to sign or verify model artifacts."
        )
    return str(resolved).encode("utf-8")


def compute_receipt_hmac(
    namespace: str,
    payload: str,
    secret_key: Optional[str] = None,
) -> str:
    """Compute a domain-separated HMAC-SHA256 digest for analytical/evaluation audit receipts."""
    if not isinstance(namespace, str) or not namespace.strip():
        raise SecurityValidationError("Receipt HMAC namespace must be a non-empty string.")
    clean_ns = namespace.strip()
    if ":" in clean_ns or "\x00" in clean_ns:
        raise SecurityValidationError(
            f"Receipt HMAC namespace must not contain ':' or null bytes, got {namespace!r}."
        )
    if not isinstance(payload, str):
        raise SecurityValidationError(
            f"Receipt HMAC payload must be a string, got {type(payload).__name__}."
        )
    key_bytes = _resolve_hmac_secret(secret_key)
    message = f"{clean_ns}:{payload}".encode("utf-8")
    return hmac.new(key_bytes, message, hashlib.sha256).hexdigest()


def sign_model_artifact(
    artifact_path: Any,
    secret_key: Optional[str] = None,
) -> Path:
    """Generate an HMAC-SHA256 signature sidecar (.sig) for a serialized model file.

    Args:
        artifact_path: Path to serialized model file (e.g., model.joblib).
        secret_key: Optional HMAC key. Defaults to NEXTOMNI_STOCK_HMAC_SECRET env var.

    Returns:
        Path to the generated signature file.
    """
    path = validate_model_filepath(artifact_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact file not found: {path}")

    key_bytes = _resolve_hmac_secret(secret_key)
    file_bytes = path.read_bytes()
    signature = hmac.new(key_bytes, file_bytes, hashlib.sha256).hexdigest()

    sig_path = path.with_name(f"{path.name}.sig")
    sig_path.write_text(signature, encoding="utf-8")
    return sig_path


def verify_model_artifact(
    artifact_path: Any,
    secret_key: Optional[str] = None,
) -> bool:
    """Verify the cryptographic HMAC-SHA256 signature of a serialized model file.

    Args:
        artifact_path: Path to serialized model file.
        secret_key: Optional HMAC key. Defaults to NEXTOMNI_STOCK_HMAC_SECRET env var.

    Returns:
        True if the signature exists and exactly matches the model bytes, False otherwise.
    """
    key_bytes = _resolve_hmac_secret(secret_key)

    path = validate_model_filepath(artifact_path)
    if not path.is_file():
        return False

    sig_path = path.with_name(f"{path.name}.sig")
    if not sig_path.is_file():
        return False

    try:
        stored_sig = sig_path.read_text(encoding="utf-8").strip()
        file_bytes = path.read_bytes()
    except (OSError, UnicodeDecodeError):
        return False

    computed_sig = hmac.new(key_bytes, file_bytes, hashlib.sha256).hexdigest()

    return hmac.compare_digest(computed_sig.lower(), stored_sig.lower())


