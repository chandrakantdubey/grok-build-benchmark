"""Unit tests for TokenBucket rate limiter."""

from __future__ import annotations

import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

from rate_limiter import TokenBucket


class FakeClock:
    """Deterministic monotonic clock for tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = start

    def __call__(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("advance must be a non-negative finite number")
        self._t += seconds


class TestTokenBucketInitialization(unittest.TestCase):
    def test_starts_at_full_capacity(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertEqual(bucket.remaining(), 10.0)

    def test_invalid_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(0, 1.0)
        with self.assertRaises(ValueError):
            TokenBucket(-1, 1.0)
        with self.assertRaises(TypeError):
            TokenBucket(1.5, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucket(True, 1.0)  # type: ignore[arg-type]

    def test_invalid_refill_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(10, 0.0)
        with self.assertRaises(ValueError):
            TokenBucket(10, -1.0)
        with self.assertRaises(ValueError):
            TokenBucket(10, float("inf"))
        with self.assertRaises(ValueError):
            TokenBucket(10, float("nan"))
        with self.assertRaises(TypeError):
            TokenBucket(10, "1.0")  # type: ignore[arg-type]


class TestTokenBucketAllow(unittest.TestCase):
    def test_single_token_consumption(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(5, 10.0, clock=clock)
        self.assertTrue(bucket.allow())
        self.assertEqual(bucket.remaining(), 4.0)

    def test_exhaustion(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(2, 1.0, clock=clock)
        self.assertTrue(bucket.allow())
        self.assertTrue(bucket.allow())
        self.assertFalse(bucket.allow())
        self.assertEqual(bucket.remaining(), 0.0)

    def test_reject_does_not_consume(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(3, 1.0, clock=clock)
        bucket.allow(2)
        self.assertFalse(bucket.allow(2))
        self.assertEqual(bucket.remaining(), 1.0)
        self.assertTrue(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 0.0)

    def test_multiple_token_requests(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertTrue(bucket.allow(7))
        self.assertEqual(bucket.remaining(), 3.0)
        self.assertFalse(bucket.allow(4))
        self.assertEqual(bucket.remaining(), 3.0)
        self.assertTrue(bucket.allow(3))

    def test_partial_refill(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(10, 2.0, clock=clock)  # 2 tokens/sec
        for _ in range(10):
            bucket.allow()
        self.assertEqual(bucket.remaining(), 0.0)
        clock.advance(1.5)  # +3 tokens, capped logic: min(10, 0+3) = 3
        self.assertEqual(bucket.remaining(), 3.0)
        self.assertTrue(bucket.allow(3))
        self.assertFalse(bucket.allow(1))

    def test_capacity_limit_on_refill(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(5, 100.0, clock=clock)
        bucket.allow(5)
        clock.advance(10.0)  # would add 1000, cap at 5
        self.assertEqual(bucket.remaining(), 5.0)

    def test_invalid_allow_tokens(self) -> None:
        bucket = TokenBucket(10, 1.0)
        with self.assertRaises(ValueError):
            bucket.allow(0)
        with self.assertRaises(ValueError):
            bucket.allow(-1)
        with self.assertRaises(TypeError):
            bucket.allow(1.5)  # type: ignore[arg-type]


class TestDeterministicTime(unittest.TestCase):
    def test_refill_without_sleep(self) -> None:
        clock = FakeClock(100.0)
        bucket = TokenBucket(20, 5.0, clock=clock)
        self.assertTrue(bucket.allow(20))
        clock.advance(2.0)
        self.assertEqual(bucket.remaining(), 10.0)
        self.assertTrue(bucket.allow(10))
        clock.advance(0.4)
        self.assertAlmostEqual(bucket.remaining(), 2.0)


class TestConcurrentAccess(unittest.TestCase):
    def test_concurrent_allow_never_negative_remaining(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(100, 1000.0, clock=clock)
        errors: list[str] = []
        lock = threading.Lock()

        def worker() -> int:
            allowed = 0
            for _ in range(50):
                if bucket.allow():
                    allowed += 1
            return allowed

        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = [executor.submit(worker) for _ in range(16)]
            total_allowed = sum(f.result() for f in as_completed(futures))

        rem = bucket.remaining()
        if rem < -1e-9:
            errors.append(f"remaining went negative: {rem}")
        self.assertEqual(total_allowed, 100)
        self.assertAlmostEqual(rem, 0.0, places=6)
        self.assertEqual(errors, [])

    def test_concurrent_remaining_consistent(self) -> None:
        bucket = TokenBucket(50, 10.0)
        stop = threading.Event()

        def stress() -> None:
            while not stop.is_set():
                bucket.allow()
                r = bucket.remaining()
                if r < 0 or r > 50:
                    raise AssertionError(f"invalid remaining: {r}")

        threads = [threading.Thread(target=stress) for _ in range(8)]
        for t in threads:
            t.start()
        stop.wait(timeout=0.25)
        stop.set()
        for t in threads:
            t.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()