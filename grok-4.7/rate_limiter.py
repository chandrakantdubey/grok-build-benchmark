"""Thread-safe token-bucket rate limiter.

Tokens accumulate continuously at ``refill_rate`` per second of clock time,
capped at ``capacity``. Each decision rewinds the balance from the last
checkpoint with a constant amount of arithmetic, so a call uses O(1) time
and the limiter retains O(1) memory no matter how many requests it sees.

``allow`` either removes the requested tokens or leaves them in the bucket.
Concurrent callers share one mutex, so two grants cannot spend the same
token.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

__all__ = ["TokenBucket"]

# Every integer in [0, 2**53] is exact in IEEE-754 binary64, and subtracting
# one token from any such balance produces a strictly smaller float. Above
# this, rounding can erase a one-token debit and approve unlimited traffic.
_MAX_EXACT_CAPACITY = 2**53

# Integers whose bit length exceeds this are >= 2**1024, outside the finite
# float range, and therefore larger than any balance this bucket can hold.
_OVERFLOW_INT_BITS = 1024

Clock = Callable[[], float]


def _display(value: object) -> str:
    """Return a short rendering of a rejected number.

    Huge integers are not interpolated into the message; a multi-megabyte
    ``int`` would turn one bad call into an expensive log line.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 64:
        return "an integer with more than 64 bits"
    return repr(value)


def _require_positive_int(name: str, value: object) -> int:
    """Return ``value`` when it is a positive ``int``.

    ``bool`` is rejected even though it subclasses ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {_display(value)}")
    return value


def _require_capacity(value: object) -> float:
    """Validate ``capacity`` and return it as an exact float."""
    capacity = _require_positive_int("capacity", value)
    if capacity > _MAX_EXACT_CAPACITY:
        raise ValueError(
            "capacity must be <= "
            f"{_MAX_EXACT_CAPACITY} so every token count stays exact"
        )
    return float(capacity)


def _require_refill_rate(value: object) -> float:
    """Validate ``refill_rate`` and return it as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"refill_rate must be a real number, got {type(value).__name__}"
        )
    try:
        rate = float(value)
    except OverflowError as exc:
        raise ValueError("refill_rate must be a finite positive number") from exc
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(
            f"refill_rate must be a finite positive number, got {_display(value)}"
        )
    return rate


def _require_timestamp(value: object) -> float:
    """Validate a clock reading and return it as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"clock() must return a real number, got {type(value).__name__}"
        )
    try:
        now = float(value)
    except OverflowError as exc:
        raise ValueError("clock() must return a finite number") from exc
    if not math.isfinite(now):
        raise ValueError(
            f"clock() must return a finite number, got {_display(value)}"
        )
    return now


class TokenBucket:
    """In-process rate limiter that hands out tokens from a refilled bucket.

    The bucket starts full. Elapsed time comes from ``clock``, which must
    return seconds and defaults to :func:`time.monotonic`. A controllable
    clock makes tests deterministic without sleeping.

    The only mutable state is the current balance and the time it was last
    brought forward. Both move together under one :class:`threading.Lock`.
    The clock is read while that lock is held, so it must return quickly and
    must not call back into the same bucket (that would deadlock).

    This protects threads in a single process. It is not a distributed
    limiter and it does not coordinate across processes.
    """

    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        clock: Clock = time.monotonic,
    ) -> None:
        """Create a bucket that starts full.

        Args:
            capacity: Maximum tokens the bucket can hold. Must be an integer
                in ``1 .. 2**53`` so balances stay exact in float arithmetic.
            refill_rate: Tokens added per second of clock time. Must be finite
                and greater than zero. Integral values are accepted.
            clock: Callable returning the current time in seconds. Steps that
                move backward are ignored so a faulty clock cannot mint tokens.

        Raises:
            TypeError: ``capacity`` is not an int, ``refill_rate`` is not a
                real number, or ``clock`` is not callable.
            ValueError: ``capacity`` or ``refill_rate`` is out of range, or
                the first clock reading is not a finite real number.
        """
        capacity_tokens = _require_capacity(capacity)
        rate = _require_refill_rate(refill_rate)
        if not callable(clock):
            raise TypeError(f"clock must be callable, got {type(clock).__name__}")
        now = _require_timestamp(clock())

        self._capacity = capacity_tokens
        self._refill_rate = rate
        self._clock = clock
        self._lock = threading.Lock()
        # Published only after validation so a failed constructor never
        # hands the caller a usable, half-initialized limiter.
        self._tokens = capacity_tokens
        self._updated_at = now

    def allow(self, tokens: int = 1) -> bool:
        """Consume ``tokens`` if the bucket currently has them.

        Args:
            tokens: Positive number of tokens this request needs. Defaults
                to 1.

        Returns:
            ``True`` when those tokens were present and have been removed.
            ``False`` when they were not. A denial removes nothing, including
            when ``tokens`` exceeds ``capacity`` (the bucket can never hold
            enough to satisfy that request).

        Raises:
            TypeError: ``tokens`` is not an int, or the clock returns a
                non-numeric reading.
            ValueError: ``tokens`` is less than 1, or the clock returns a
                non-finite number.
        """
        amount = _require_positive_int("tokens", tokens)
        with self._lock:
            self._refill()
            # Reject enormous counts before comparing them with the balance.
            # The comparison is exact, but it is not O(1) for a million-digit
            # integer; anything past the finite float range cannot fit.
            if amount.bit_length() > _OVERFLOW_INT_BITS or self._tokens < amount:
                return False
            updated = self._tokens - amount
            # Fail closed if rounding ever drops the debit. Granting here
            # would leave the balance unchanged and approve every later call.
            if updated >= self._tokens:
                return False
            self._tokens = updated
            return True

    def remaining(self) -> float:
        """Return the balance after refilling up to the current clock time.

        The value may be fractional because refill is continuous. It is only
        a snapshot: another thread may consume tokens before the caller acts
        on it. Spend tokens with :meth:`allow`.

        Raises:
            TypeError: The clock returns a non-numeric reading.
            ValueError: The clock returns a non-finite number.
        """
        with self._lock:
            self._refill()
            return self._tokens

    def _refill(self) -> None:
        """Advance the balance to the current clock reading.

        The caller must hold ``_lock``. A clock step that is zero or negative
        leaves the balance and the checkpoint unchanged. Moving the checkpoint
        backward would grant a burst once the clock caught up. A forward step
        whose added tokens round away to nothing also leaves the checkpoint
        unchanged, so those fractions can accumulate.
        """
        now = _require_timestamp(self._clock())
        elapsed = now - self._updated_at
        if elapsed <= 0.0:
            return
        replenished = self._tokens + elapsed * self._refill_rate
        if not math.isfinite(replenished) or replenished >= self._capacity:
            self._tokens = self._capacity
            self._updated_at = now
            return
        # A step smaller than the spacing between floats must not move the
        # checkpoint. Keeping it lets later calls accumulate that time into
        # a balance the float can actually store.
        if replenished == self._tokens:
            return
        self._tokens = replenished
        self._updated_at = now

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"capacity={self._capacity:g}, "
            f"refill_rate={self._refill_rate:g})"
        )
