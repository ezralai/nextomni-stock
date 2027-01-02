"""Track 128: Hardening src/security/validators.py & src/security/audit.py."""

from pathlib import Path
import pytest

from src.security.audit import compute_receipt_hmac
from src.security.validators import (
    SecurityValidationError,
    assert_safe_model_path,
    mask_secret,
    validate_model_filepath,
)


class TestValidatorsHardening:
    """Verify non-str filepath, null-byte path, and non-bool visible_chars guards."""

    def test_validate_model_filepath_rejects_none_and_non_path_types(self) -> None:
        with pytest.raises(SecurityValidationError, match="Invalid filepath type"):
            validate_model_filepath(None)  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError, match="Invalid filepath type"):
            validate_model_filepath(12345)  # type: ignore[arg-type]

    def test_assert_safe_model_path_rejects_null_byte(self, tmp_path: Path) -> None:
        with pytest.raises(SecurityValidationError, match="null byte"):
            assert_safe_model_path(Path(str(tmp_path / "model\x00.joblib")), tmp_path)

    def test_mask_secret_rejects_bool_and_float_visible_chars(self) -> None:
        with pytest.raises(ValueError, match="visible_chars"):
            mask_secret("super_secret_token", visible_chars=True)
        with pytest.raises(ValueError, match="visible_chars"):
            mask_secret("super_secret_token", visible_chars=2.5)  # type: ignore[arg-type]
        assert mask_secret("super_secret_token", visible_chars=2) == "su**************en"


class TestAuditHardening:
    """Verify strict HMAC domain separation and secret/payload type safety."""

    def test_compute_receipt_hmac_rejects_colon_namespace_and_non_str_secret_or_payload(self) -> None:
        with pytest.raises(SecurityValidationError, match="namespace"):
            compute_receipt_hmac("cpcv:inject", "payload", secret_key="unit-test-secret")
        with pytest.raises(SecurityValidationError, match="namespace"):
            compute_receipt_hmac("cpcv\x00", "payload", secret_key="unit-test-secret")
        with pytest.raises(SecurityValidationError, match="payload"):
            compute_receipt_hmac("cpcv", None, secret_key="unit-test-secret")  # type: ignore[arg-type]
        with pytest.raises(SecurityValidationError, match="secret_key"):
            compute_receipt_hmac("cpcv", "payload", secret_key=True)  # type: ignore[arg-type]

        sig = compute_receipt_hmac("cpcv", "payload", secret_key="unit-test-secret")
        assert len(sig) == 64
