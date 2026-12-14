"""Track 36 regression tests for audit manifest tamper detection, artifact signing, and rate limiter bounds."""

from pathlib import Path
import pytest

from src.data.rate_limiter import ProviderQuotaTracker, get_quota_tracker
from src.security.audit import (
    compute_receipt_hmac,
    generate_audit_manifest,
    sign_model_artifact,
    verify_audit_manifest,
    verify_model_artifact,
)
from src.security.validators import SecurityValidationError


def test_audit_manifest_detects_field_tampering_even_when_stored_audit_hash_unchanged():
    records = [
        {"prediction_id": "p1", "predicted_price": 100.0, "audit_hash": "static_hash_1"},
        {"prediction_id": "p2", "predicted_price": 105.0, "audit_hash": "static_hash_2"},
    ]
    manifest = generate_audit_manifest(records)
    assert verify_audit_manifest(records, manifest) is True

    # Attacker alters predicted_price while keeping audit_hash identical
    tampered_content_only = [
        {"prediction_id": "p1", "predicted_price": 100.0, "audit_hash": "static_hash_1"},
        {"prediction_id": "p2", "predicted_price": 999.99, "audit_hash": "static_hash_2"},
    ]
    assert verify_audit_manifest(tampered_content_only, manifest) is False


def test_receipt_hmac_namespace_and_artifact_signing_safety(tmp_path: Path):
    with pytest.raises(SecurityValidationError, match="namespace"):
        compute_receipt_hmac("   ", "payload")

    with pytest.raises(SecurityValidationError, match="Path traversal"):
        sign_model_artifact("../escape.joblib")
    with pytest.raises(SecurityValidationError, match="Path traversal"):
        verify_model_artifact("../escape.joblib")

    # Corrupted binary .sig file must fail closed (False) without UnicodeDecodeError
    model_file = tmp_path / "m.joblib"
    model_file.write_bytes(b"fake-model-bytes")
    sig_file = tmp_path / "m.joblib.sig"
    sig_file.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")
    assert verify_model_artifact(model_file) is False


def test_rate_limiter_validates_provider_and_quota_bounds():
    with pytest.raises(ValueError, match="provider"):
        ProviderQuotaTracker("", max_requests_per_minute=8)
    with pytest.raises(ValueError, match="max_requests_per_minute"):
        ProviderQuotaTracker("TwelveData", max_requests_per_minute=0)
    with pytest.raises(ValueError, match="provider"):
        get_quota_tracker("   ")
    with pytest.raises(ValueError, match="max_requests_per_minute"):
        get_quota_tracker("TestProviderTrack36", max_requests_per_minute=-5)
