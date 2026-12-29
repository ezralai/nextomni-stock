"""Track 73 regression tests for ProviderQuotaTracker and ExchangeSessionEngine hardening."""

from datetime import datetime
import pytest

from src.data.rate_limiter import ProviderQuotaTracker, get_quota_tracker
from src.data.session_status import ExchangeSessionEngine, STATUS_OPEN, STATUS_WEEKEND


def test_rate_limiter_rejects_bool_float_limits_and_shares_case_insensitive_singleton():
    for bad in (True, False, 0, -2, 2.5):
        with pytest.raises(ValueError, match="max_requests_per_minute"):
            ProviderQuotaTracker("Track73Prov", max_requests_per_minute=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_requests_per_minute"):
            get_quota_tracker("Track73Prov", max_requests_per_minute=bad)  # type: ignore[arg-type]

    t1 = get_quota_tracker("Track73UniqueProvider", max_requests_per_minute=5)
    t2 = get_quota_tracker("track73uniqueprovider", max_requests_per_minute=5)
    assert t1 is t2


def test_session_engine_handles_out_of_bounds_dates_and_validates_as_of_type():
    # Far-future weekday outside exchange_calendars bounds must gracefully fall back without DateOutOfBounds
    far_future_weekday = datetime(2040, 6, 12, 11, 0, 0)  # Tuesday
    info = ExchangeSessionEngine.get_status("XNYS", as_of=far_future_weekday)
    assert info.status == STATUS_OPEN
    assert info.is_open is True

    far_future_weekend = datetime(2040, 6, 16, 11, 0, 0)  # Saturday
    wknd_info = ExchangeSessionEngine.get_status("XKLS", as_of=far_future_weekend)
    assert wknd_info.status == STATUS_WEEKEND
    assert wknd_info.is_open is False

    with pytest.raises(TypeError, match="as_of"):
        ExchangeSessionEngine.get_status("XNYS", as_of="2025-01-02")  # type: ignore[arg-type]
