"""Unit tests for the TokenBucket rate limiter."""

from __future__ import annotations

import math
import threading
import unittest

from rate_limiter import TokenBucket


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


class TokenBucketInitTests(unittest.TestCase):
    def test_starts_at_full_capacity(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=10, refill_rate=1.0, clock=clock)
        self.assertEqual(bucket.remaining(), 10.0)

    def test_rejects_non_positive_capacity(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(capacity=0, refill_rate=1.0)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=-1, refill_rate=1.0)

    def test_rejects_non_integer_capacity(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucket(capacity=1.5, refill_rate=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucket(capacity=True, refill_rate=1.0)  # type: ignore[arg-type]

    def test_rejects_non_positive_refill_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, refill_rate=0.0)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, refill_rate=-0.5)

    def test_rejects_non_finite_refill_rate(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, refill_rate=math.inf)
        with self.assertRaises(ValueError):
            TokenBucket(capacity=1, refill_rate=math.nan)

    def test_rejects_non_numeric_refill_rate(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucket(capacity=1, refill_rate="1")  # type: ignore[arg-type]


class TokenBucketAllowTests(unittest.TestCase):
    def test_allow_consumes_default_one_token(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=5, refill_rate=1.0, clock=clock)
        self.assertTrue(bucket.allow())
        self.assertEqual(bucket.remaining(), 4.0)

    def test_exhaustion_rejects_without_consuming(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=2, refill_rate=1.0, clock=clock)
        self.assertTrue(bucket.allow())
        self.assertTrue(bucket.allow())
        remaining = bucket.remaining()
        self.assertEqual(remaining, 0.0)
        self.assertFalse(bucket.allow())
        self.assertEqual(bucket.remaining(), remaining)

    def test_multiple_token_request(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=10, refill_rate=1.0, clock=clock)
        self.assertTrue(bucket.allow(3))
        self.assertEqual(bucket.remaining(), 7.0)
        self.assertFalse(bucket.allow(8))
        self.assertEqual(bucket.remaining(), 7.0)
        self.assertTrue(bucket.allow(7))
        self.assertEqual(bucket.remaining(), 0.0)

    def test_rejects_invalid_token_counts(self) -> None:
        bucket = TokenBucket(capacity=5, refill_rate=1.0, clock=FakeClock())
        with self.assertRaises(ValueError):
            bucket.allow(0)
        with self.assertRaises(ValueError):
            bucket.allow(-2)
        with self.assertRaises(TypeError):
            bucket.allow(1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.allow(True)  # type: ignore[arg-type]


class TokenBucketRefillTests(unittest.TestCase):
    def test_partial_refill_from_elapsed_time(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=10, refill_rate=2.0, clock=clock)
        self.assertTrue(bucket.allow(10))
        self.assertEqual(bucket.remaining(), 0.0)
        clock.advance(1.5)  # 3 tokens at 2/s
        self.assertAlmostEqual(bucket.remaining(), 3.0)
        self.assertTrue(bucket.allow(2))
        self.assertAlmostEqual(bucket.remaining(), 1.0)

    def test_never_exceeds_capacity(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=4, refill_rate=100.0, clock=clock)
        clock.advance(10.0)
        self.assertEqual(bucket.remaining(), 4.0)
        self.assertTrue(bucket.allow(1))
        clock.advance(100.0)
        self.assertEqual(bucket.remaining(), 4.0)

    def test_deterministic_time_progression_without_sleep(self) -> None:
        clock = FakeClock(start=100.0)
        bucket = TokenBucket(capacity=5, refill_rate=1.0, clock=clock)
        self.assertTrue(bucket.allow(5))
        clock.advance(0.25)
        self.assertAlmostEqual(bucket.remaining(), 0.25)
        clock.advance(0.75)
        self.assertAlmostEqual(bucket.remaining(), 1.0)
        clock.advance(10)
        self.assertEqual(bucket.remaining(), 5.0)

    def test_zero_elapsed_does_not_change_tokens(self) -> None:
        clock = FakeClock()
        bucket = TokenBucket(capacity=3, refill_rate=10.0, clock=clock)
        self.assertTrue(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 2.0)
        self.assertEqual(bucket.remaining(), 2.0)


class TokenBucketConcurrencyTests(unittest.TestCase):
    def test_concurrent_access_never_overconsumes(self) -> None:
        clock = FakeClock()
        capacity = 200
        bucket = TokenBucket(capacity=capacity, refill_rate=1.0, clock=clock)
        successes = []
        barrier = threading.Barrier(20)

        def worker() -> None:
            barrier.wait()
            granted = 0
            for _ in range(50):
                if bucket.allow():
                    granted += 1
            successes.append(granted)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(sum(successes), capacity)
        self.assertEqual(bucket.remaining(), 0.0)


if __name__ == "__main__":
    unittest.main()
