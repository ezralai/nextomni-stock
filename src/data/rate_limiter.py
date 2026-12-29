"""Provider rate limiting and quota telemetry tracking for NextOmni Stock.

Implements thread-safe sliding window rate limiting and telemetry tracking
to prevent API quota exhaustion and log automated provider failovers.
"""

from dataclasses import asdict, dataclass
from numbers import Integral
import threading
import time
from typing import Dict, List, Optional


@dataclass
class QuotaTelemetryReceipt:
    """Diagnostic receipt documenting API quota consumption and health."""
    provider: str
    total_requests: int
    requests_last_minute: int
    max_requests_per_minute: int
    failover_count: int
    quota_remaining: int
    is_throttled: bool
    last_request_time: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ProviderQuotaTracker:
    """Thread-safe sliding-window token tracker for external market data APIs."""

    def __init__(self, provider: str, max_requests_per_minute: int = 8):
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string.")
        if (
            isinstance(max_requests_per_minute, bool)
            or not isinstance(max_requests_per_minute, Integral)
            or int(max_requests_per_minute) < 1
        ):
            raise ValueError(f"max_requests_per_minute must be >= 1, got {max_requests_per_minute}")
        self.provider = provider.strip()
        self.max_requests_per_minute = int(max_requests_per_minute)
        self._timestamps: List[float] = []
        self._total_requests: int = 0
        self._failover_count: int = 0
        self._last_request_time: Optional[float] = None
        self._lock = threading.Lock()

    def _purge_stale(self, now: float) -> None:
        """Purge timestamps older than 60 seconds (must be called with lock held)."""
        cutoff = now - 60.0
        self._timestamps = [t for t in self._timestamps if t >= cutoff]

    def acquire(self) -> bool:
        """Attempt to acquire a request token within the 60-second sliding window.

        Returns:
            True if permitted and token recorded; False if rate limit reached.
        """
        with self._lock:
            now_mono = time.monotonic()
            self._purge_stale(now_mono)
            if len(self._timestamps) >= self.max_requests_per_minute:
                return False

            self._timestamps.append(now_mono)
            self._total_requests += 1
            self._last_request_time = time.time()
            return True

    def record_failover(self) -> None:
        """Record an automated provider failover event."""
        with self._lock:
            self._failover_count += 1

    def get_telemetry(self) -> QuotaTelemetryReceipt:
        """Retrieve point-in-time quota utilization and health telemetry."""
        with self._lock:
            now_mono = time.monotonic()
            self._purge_stale(now_mono)
            current_window = len(self._timestamps)
            remaining = max(0, self.max_requests_per_minute - current_window)
            throttled = current_window >= self.max_requests_per_minute

            return QuotaTelemetryReceipt(
                provider=self.provider,
                total_requests=self._total_requests,
                requests_last_minute=current_window,
                max_requests_per_minute=self.max_requests_per_minute,
                failover_count=self._failover_count,
                quota_remaining=remaining,
                is_throttled=throttled,
                last_request_time=self._last_request_time,
            )

    def reset(self) -> None:
        """Reset internal metrics (useful in unit testing)."""
        with self._lock:
            self._timestamps.clear()
            self._total_requests = 0
            self._failover_count = 0
            self._last_request_time = None


_REGISTRY: Dict[str, ProviderQuotaTracker] = {}
_REGISTRY_LOCK = threading.Lock()


def get_quota_tracker(provider: str, max_requests_per_minute: int = 8) -> ProviderQuotaTracker:
    """Retrieve or create singleton quota tracker for a specific provider (case-insensitive key)."""
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("provider must be a non-empty string.")
    if (
        isinstance(max_requests_per_minute, bool)
        or not isinstance(max_requests_per_minute, Integral)
        or int(max_requests_per_minute) < 1
    ):
        raise ValueError(f"max_requests_per_minute must be >= 1, got {max_requests_per_minute}")
    display_name = provider.strip()
    key = display_name.lower()
    with _REGISTRY_LOCK:
        if key not in _REGISTRY:
            _REGISTRY[key] = ProviderQuotaTracker(
                provider=display_name, max_requests_per_minute=int(max_requests_per_minute)
            )
        return _REGISTRY[key]
