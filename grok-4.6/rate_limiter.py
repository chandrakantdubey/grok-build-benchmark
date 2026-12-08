"""Thread-safe token-bucket rate limiter (standard library only)."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_finite_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


class TokenBucket:
    """A thread-safe token bucket for API rate limiting.

    Tokens refill continuously at ``refill_rate`` tokens per second, never
    exceeding ``capacity``. The bucket starts full.

    Args:
        capacity: Maximum number of tokens the bucket may hold.
        refill_rate: Tokens added per second of elapsed monotonic time.
        clock: Callable returning a monotonic timestamp in seconds.
            Defaults to :func:`time.monotonic`. Inject a fake clock in tests.
    """

    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = float(_require_positive_int(capacity, "capacity"))
        self._refill_rate = _require_finite_positive_float(refill_rate, "refill_rate")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens = self._capacity
        self._last_refill = self._clock()
        if not math.isfinite(self._last_refill):
            raise ValueError("clock must return a finite timestamp")

    def allow(self, tokens: int = 1) -> bool:
        """Attempt to consume ``tokens`` from the bucket.

        Returns:
            True if the request is allowed and tokens were consumed.
            False if there are not enough tokens; the bucket is unchanged.

        Raises:
            TypeError: If ``tokens`` is not an int (or is a bool).
            ValueError: If ``tokens`` is not a positive integer.
        """
        requested = _require_positive_int(tokens, "tokens")
        with self._lock:
            self._refill()
            if requested > self._tokens:
                return False
            self._tokens -= requested
            return True

    def remaining(self) -> float:
        """Return the current number of tokens after applying refill."""
        with self._lock:
            self._refill()
            return self._tokens

    def _refill(self) -> None:
        now = self._clock()
        if not math.isfinite(now):
            raise ValueError("clock must return a finite timestamp")
        elapsed = now - self._last_refill
        if elapsed > 0.0:
            added = elapsed * self._refill_rate
            self._tokens = min(self._capacity, self._tokens + added)
            self._last_refill = now
        elif elapsed < 0.0:
            # Clock went backwards; do not invent tokens. Advance the
            # watermark so a later forward jump is not inflated.
            self._last_refill = now
