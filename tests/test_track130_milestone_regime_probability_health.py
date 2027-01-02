"""Track 130 Milestone: Hardening regime.py, probability.py, and security/health.py."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.analytics.probability import calculate_directional_probability
from src.analytics.regime import detect_market_regime
from src.security.health import run_system_health_audit


class TestRegimeProbabilityHealthHardening:
    """Verify DatetimeIndex sorting, bool rejection, and whitespace-secret failure."""

    def test_detect_market_regime_sorts_reversed_datetime_index(self) -> None:
        dates = pd.bdate_range("2025-01-02", periods=60)
        prices = np.linspace(100.0, 140.0, 60)
        df_asc = pd.DataFrame({"adj_close": prices}, index=dates)
        df_desc = df_asc.iloc[::-1].copy()

        r_asc = detect_market_regime(df_asc)
        r_desc = detect_market_regime(df_desc)
        assert r_asc.regime == r_desc.regime
        assert r_asc.current_price == r_desc.current_price == 140.0

    def test_calculate_directional_probability_rejects_bool_and_non_real(self) -> None:
        with pytest.raises(ValueError, match="expected_return"):
            calculate_directional_probability(True, 0.02)
        with pytest.raises(ValueError, match="residual_std"):
            calculate_directional_probability(0.01, True)
        with pytest.raises(ValueError, match="min_std"):
            calculate_directional_probability(0.01, 0.02, min_std=False)
        with pytest.raises(ValueError, match="expected_return"):
            calculate_directional_probability("0.01", 0.02)  # type: ignore[arg-type]

        prob, label = calculate_directional_probability(0.02, 0.01)
        assert prob > 0.9
        assert label == "STRONG BULLISH"

    def test_system_health_flags_whitespace_only_hmac_secret(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEXTOMNI_STOCK_HMAC_SECRET", "   ")
        receipt = run_system_health_audit(
            db_path=tmp_path / "health_ws.db",
            models_dir=tmp_path / "empty_models",
        )
        assert receipt.secret_hygiene == "FAIL"
        assert receipt.is_healthy is False
        assert "whitespace-only" in receipt.summary
