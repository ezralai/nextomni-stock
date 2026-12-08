"""Regression tests for Track 15: DataPipeline Security Validation & Empty-Sanitization Guard,
Vectorized MODWT Parseval/Causality Verification, and Centralized Domain-Separated Receipt HMAC.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest

from src.data.pipeline import DataPipeline
from src.features.wavelet import compute_modwt_decomposition
from src.security.audit import compute_receipt_hmac
from src.security.validators import SecurityValidationError


def test_data_pipeline_enforces_ticker_allowlist_and_handles_all_corrupt_ohlc(
    tmp_path: Path,
) -> None:
    """Verify DataPipeline rejects injection tickers and returns NO_DATA if all OHLC rows fail."""
    mock_provider = MagicMock()
    mock_provider.name = "MockProvider"
    # Return rows with negative prices so validate_ohlc_integrity drops 100% of rows
    mock_provider.fetch_historical_data.return_value = (
        pd.DataFrame(
            {
                "ticker": ["JPM", "JPM"],
                "exchange": ["XNYS", "XNYS"],
                "session_date": ["2025-01-02", "2025-01-03"],
                "open": [-10.0, -11.0],
                "high": [-5.0, -6.0],
                "low": [-15.0, -16.0],
                "close": [-10.0, -11.0],
                "adj_close": [-10.0, -11.0],
                "volume": [1000, 1000],
                "data_status": ["END_OF_DAY", "END_OF_DAY"],
                "provider": ["MockProvider", "MockProvider"],
            }
        ),
        {"raw": True},
    )

    pipeline = DataPipeline(provider=mock_provider, db_path=tmp_path / "pipe.db")

    with pytest.raises(SecurityValidationError):
        pipeline.validate_inputs("JPM; DROP TABLE stocks;", "XNYS", "2025-01-01", "2025-01-10")

    res = pipeline.sync_stock("JPM", "XNYS", "2025-01-01", "2025-01-10")
    assert res["status"] == "NO_DATA"
    assert res["sessions_synced"] == 0


def test_vectorized_modwt_exact_parseval_and_causality() -> None:
    """Verify vectorized MODWT satisfies Parseval reconstruction and strict causality."""
    rng = np.random.default_rng(42)
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.5, size=256))

    details, approx = compute_modwt_decomposition(x, levels=4)
    reconstructed = approx + sum(details.values())
    np.testing.assert_allclose(reconstructed, x, atol=1e-12)

    # Strict causality: mutating future indices >= 100 must not alter indices < 100
    x_mut = x.copy()
    x_mut[100:] += 500.0
    details_m, approx_m = compute_modwt_decomposition(x_mut, levels=4)
    np.testing.assert_allclose(approx[:100], approx_m[:100], atol=0.0)
    for lvl in details:
        np.testing.assert_allclose(details[lvl][:100], details_m[lvl][:100], atol=0.0)


def test_compute_receipt_hmac_domain_separation_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify receipt HMAC uses NEXTOMNI_STOCK_HMAC_SECRET with namespace domain separation."""
    sig_cpcv = compute_receipt_hmac("cpcv", "payload-1")
    sig_dsr = compute_receipt_hmac("dsr", "payload-1")
    assert len(sig_cpcv) == 64
    assert sig_cpcv != sig_dsr  # Domain separation across namespaces

    monkeypatch.delenv("NEXTOMNI_STOCK_HMAC_SECRET", raising=False)
    with pytest.raises(SecurityValidationError, match="NEXTOMNI_STOCK_HMAC_SECRET"):
        compute_receipt_hmac("cpcv", "payload-1")
