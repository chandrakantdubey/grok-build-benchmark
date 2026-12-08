"""Thread-safe token bucket rate limiter using only the standard library."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable


class TokenBucket:
    """Continuous refill token bucket with configurable capacity and refill rate.

    Tokens accrue linearly with elapsed monotonic time, capped at ``capacity``.
    All mutating operations are serialized with a lock for thread safety.

    Args:
        capacity: Maximum number of tokens the bucket can hold (positive integer).
        refill_rate: Tokens added per second (positive finite float).
        clock: Callable returning monotonic time in seconds (for testing).

    Raises:
        ValueError: If ``capacity``, ``refill_rate``, or token counts are invalid.
        TypeError: If ``capacity`` or token counts are not integers.
    """

    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._validate_capacity(capacity)
        self._validate_refill_rate(refill_rate)

        self._capacity = capacity
        self._refill_rate = refill_rate
        self._clock = clock
        self._tokens: float = float(capacity)
        self._last_refill: float = clock()
        self._lock = threading.Lock()

    @staticmethod
    def _validate_capacity(capacity: int) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise TypeError("capacity must be a positive integer")
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if not math.isfinite(float(capacity)):
            raise ValueError("capacity must be finite")

    @staticmethod
    def _validate_refill_rate(refill_rate: float) -> None:
        if not isinstance(refill_rate, (int, float)) or isinstance(refill_rate, bool):
            raise TypeError("refill_rate must be a positive finite number")
        rate = float(refill_rate)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("refill_rate must be a positive finite number")

    @staticmethod
    def _validate_tokens(tokens: int) -> None:
        if not isinstance(tokens, int) or isinstance(tokens, bool):
            raise TypeError("tokens must be a positive integer")
        if tokens <= 0:
            raise ValueError("tokens must be a positive integer")
        if not math.isfinite(float(tokens)):
            raise ValueError("tokens must be finite")

    def _refill_locked(self, now: float) -> None:
        """Update token count based on elapsed time. Caller must hold ``_lock``."""
        elapsed = now - self._last_refill
        if elapsed <= 0.0:
            return
        added = elapsed * self._refill_rate
        self._tokens = min(self._capacity, self._tokens + added)
        self._last_refill = now

    def allow(self, tokens: int = 1) -> bool:
        """Try to consume ``tokens`` from the bucket.

        Refills based on elapsed time, then deducts if enough tokens are available.
        Failed attempts do not consume tokens.

        Args:
            tokens: Number of tokens to consume (default 1).

        Returns:
            True if the request was allowed and tokens were consumed; False otherwise.
        """
        self._validate_tokens(tokens)

        with self._lock:
            now = self._clock()
            self._refill_locked(now)
            if self._tokens < float(tokens):
                return False
            self._tokens -= float(tokens)
            return True

    def remaining(self) -> float:
        """Return the current token balance after applying any pending refill."""
        with self._lock:
            now = self._clock()
            self._refill_locked(now)
            return self._tokens