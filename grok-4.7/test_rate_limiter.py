"""Tests for the thread-safe token bucket in ``rate_limiter``."""

from __future__ import annotations

import inspect
import math
import threading
import time
import unittest

from rate_limiter import TokenBucket


class ManualClock:
    """Clock that moves only when a test advances it."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestInitialization(unittest.TestCase):
    """Bucket configuration and the full starting balance."""

    def test_starts_full_at_the_injected_time(self) -> None:
        clock = ManualClock(1_000_000.0)
        bucket = TokenBucket(4, 2.0, clock=clock)
        self.assertIsInstance(bucket.remaining(), float)
        self.assertEqual(bucket.remaining(), 4.0)
        # Checkpoint must be the injected time. A half-second step at
        # 2 tokens/second adds one token; anchoring at zero would cap at 4.
        # 0.5 is exact in binary64, including when added to 1_000_000.
        self.assertTrue(bucket.allow(4))
        clock.advance(0.5)
        self.assertEqual(bucket.remaining(), 1.0)

    def test_starts_full_with_a_negative_timestamp(self) -> None:
        clock = ManualClock(-5.0)
        bucket = TokenBucket(2, 1.0, clock=clock)
        self.assertEqual(bucket.remaining(), 2.0)
        self.assertTrue(bucket.allow(2))
        clock.advance(0.5)
        self.assertEqual(bucket.remaining(), 0.5)

    def test_idle_time_does_not_raise_a_full_bucket(self) -> None:
        clock = ManualClock(0.0)
        bucket = TokenBucket(3, 1.0, clock=clock)
        clock.advance(100.0)
        self.assertEqual(bucket.remaining(), 3.0)
        self.assertTrue(bucket.allow(3))
        self.assertFalse(bucket.allow(1))

    def test_default_clock_is_monotonic_and_grants_once(self) -> None:
        parameter = inspect.signature(TokenBucket.__init__).parameters["clock"]
        self.assertIs(parameter.default, time.monotonic)
        allow_parameter = inspect.signature(TokenBucket.allow).parameters["tokens"]
        self.assertEqual(allow_parameter.default, 1)
        # 1e-9 tokens per second cannot refill a whole token between two calls.
        bucket = TokenBucket(1, 1e-9)
        self.assertIs(bucket.allow(), True)
        self.assertIs(bucket.allow(), False)

    def test_integral_refill_rate_is_accepted(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 2, clock)
        self.assertEqual(bucket.remaining(), 5.0)
        self.assertIn("TokenBucket", repr(bucket))
        self.assertIn("5", repr(bucket))
        self.assertIn("2", repr(bucket))

    def test_buckets_sharing_a_clock_are_independent(self) -> None:
        clock = ManualClock()
        first = TokenBucket(1, 1.0, clock=clock)
        second = TokenBucket(1, 1.0, clock=clock)
        self.assertTrue(first.allow())
        self.assertFalse(first.allow())
        self.assertTrue(second.allow())
        clock.advance(1.0)
        self.assertTrue(first.allow())
        self.assertTrue(second.allow())

    def test_max_exact_capacity_debits_exactly(self) -> None:
        clock = ManualClock()
        capacity = 2**53
        bucket = TokenBucket(capacity, 1.0, clock=clock)
        self.assertTrue(bucket.allow(1))
        self.assertEqual(bucket.remaining(), float(capacity - 1))
        self.assertTrue(bucket.allow(capacity - 1))
        self.assertEqual(bucket.remaining(), 0.0)
        self.assertFalse(bucket.allow(1))


class TestExhaustion(unittest.TestCase):
    """Spending the balance down to empty."""

    def test_single_token_requests_stop_at_capacity(self) -> None:
        clock = ManualClock()
        capacity = 1000
        bucket = TokenBucket(capacity, 1.0, clock=clock)
        granted = sum(1 for _ in range(capacity + 50) if bucket.allow(1))
        self.assertEqual(granted, capacity)
        self.assertEqual(bucket.remaining(), 0.0)
        self.assertIs(bucket.allow(), False)
        self.assertEqual(bucket.remaining(), 0.0)

    def test_time_standing_still_does_not_refill(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(2, 50.0, clock=clock)
        self.assertTrue(bucket.allow())
        self.assertTrue(bucket.allow())
        self.assertFalse(bucket.allow())
        self.assertEqual(bucket.remaining(), 0.0)


class TestPartialRefill(unittest.TestCase):
    """Continuous refill from elapsed monotonic time."""

    def test_fractional_refill_accumulates_once_per_elapsed_second(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertTrue(bucket.allow(10))
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), 0.25)
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), 0.5)
        # A second read at the same timestamp must not grant the interval again.
        self.assertEqual(bucket.remaining(), 0.5)

    def test_denied_request_keeps_the_fractional_balance(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertTrue(bucket.allow(10))
        clock.advance(0.5)
        self.assertFalse(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 0.5)
        clock.advance(0.5)
        self.assertTrue(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 0.0)

    def test_sub_ulp_refill_is_retained_until_it_is_representable(self) -> None:
        clock = ManualClock()
        capacity = 2**53
        bucket = TokenBucket(capacity, 1.0, clock=clock)
        self.assertTrue(bucket.allow(4))
        start = float(capacity - 4)
        # At this magnitude the unit in the last place is 2, so 0.25s and
        # 0.50s round away. The checkpoint must stay put so 0.75s becomes
        # one token instead of three discarded fragments.
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), start)
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), start)
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), start + 1.0)

    def test_exact_partial_refill_then_spend(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 2.5, clock=clock)
        self.assertTrue(bucket.allow(5))
        clock.advance(0.5)
        self.assertEqual(bucket.remaining(), 1.25)
        self.assertFalse(bucket.allow(2))
        self.assertEqual(bucket.remaining(), 1.25)
        self.assertTrue(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 0.25)

    def test_sequence_stays_inside_the_bucket(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 2.0, clock=clock)
        for delay, request in (
            (0.0, 1),
            (0.25, 5),
            (0.25, 2),
            (1.0, 1),
            (0.0, 3),
            (3.0, 5),
            (0.5, 1),
        ):
            clock.advance(delay)
            bucket.allow(request)
            left = bucket.remaining()
            self.assertGreaterEqual(left, 0.0)
            self.assertLessEqual(left, 5.0)
            self.assertTrue(math.isfinite(left))


class TestCapacityLimit(unittest.TestCase):
    """Refill stops at the configured ceiling."""

    def test_long_idle_after_empty_refills_only_to_capacity(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 1.0, clock=clock)
        self.assertTrue(bucket.allow(5))
        clock.advance(1_000.0)
        self.assertEqual(bucket.remaining(), 5.0)
        self.assertTrue(bucket.allow(5))
        self.assertFalse(bucket.allow(1))
        self.assertEqual(bucket.remaining(), 0.0)

    def test_huge_time_jump_and_huge_rate_still_cap(self) -> None:
        clock = ManualClock(0.0)
        bucket = TokenBucket(5, 1e308, clock=clock)
        self.assertTrue(bucket.allow(5))
        clock.now = 1e308
        self.assertEqual(bucket.remaining(), 5.0)
        self.assertTrue(bucket.allow(5))
        self.assertFalse(bucket.allow(1))


class TestMultipleTokens(unittest.TestCase):
    """Requests that spend more than one token."""

    def test_spend_and_deny_without_partial_consumption(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertTrue(bucket.allow(4))
        self.assertEqual(bucket.remaining(), 6.0)
        self.assertFalse(bucket.allow(7))
        self.assertEqual(bucket.remaining(), 6.0)
        self.assertTrue(bucket.allow(6))
        self.assertEqual(bucket.remaining(), 0.0)
        self.assertFalse(bucket.allow(1))

    def test_request_larger_than_capacity_is_denied(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 1.0, clock=clock)
        self.assertFalse(bucket.allow(6))
        self.assertFalse(bucket.allow(1 << 5000))
        self.assertEqual(bucket.remaining(), 5.0)
        self.assertTrue(bucket.allow(tokens=5))
        self.assertEqual(bucket.remaining(), 0.0)

    def test_keyword_request_matches_positional(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(3, 1.0, clock=clock)
        self.assertTrue(bucket.allow(tokens=2))
        self.assertEqual(bucket.remaining(), 1.0)


class TestInvalidInputs(unittest.TestCase):
    """Rejected configuration, clock readings, and token counts."""

    def test_invalid_capacity(self) -> None:
        cases = (
            (0, ValueError),
            (-1, ValueError),
            (True, TypeError),
            (False, TypeError),
            (1.5, TypeError),
            (1.0, TypeError),
            ("5", TypeError),
            (None, TypeError),
            (2**53 + 1, ValueError),
        )
        for capacity, expected in cases:
            with self.subTest(capacity=capacity):
                with self.assertRaises(expected):
                    TokenBucket(capacity, 1.0)

    def test_capacity_above_exact_float_range(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(10**10000, 1.0)

    def test_invalid_refill_rate(self) -> None:
        cases = (
            (0, ValueError),
            (0.0, ValueError),
            (-1, ValueError),
            (-0.1, ValueError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (float("-inf"), ValueError),
            (True, TypeError),
            (False, TypeError),
            ("1", TypeError),
            (None, TypeError),
            (1 + 2j, TypeError),
        )
        for rate, expected in cases:
            with self.subTest(refill_rate=rate):
                with self.assertRaises(expected):
                    TokenBucket(5, rate)

    def test_refill_rate_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(5, 10**10000)

    def test_invalid_clock(self) -> None:
        for clock in (None, 1, "time.monotonic"):
            with self.subTest(clock=clock):
                with self.assertRaises(TypeError):
                    TokenBucket(5, 1.0, clock=clock)

    def test_invalid_initial_clock_reading(self) -> None:
        readings = (
            (None, TypeError),
            ("0", TypeError),
            (True, TypeError),
            (float("nan"), ValueError),
            (float("inf"), ValueError),
            (float("-inf"), ValueError),
        )
        for reading, expected in readings:
            with self.subTest(reading=reading):
                with self.assertRaises(expected):
                    TokenBucket(5, 1.0, clock=lambda value=reading: value)

    def test_invalid_token_counts_leave_the_bucket_unchanged(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(5, 1.0, clock=clock)
        cases = (
            (0, ValueError),
            (-5, ValueError),
            (True, TypeError),
            (False, TypeError),
            (1.0, TypeError),
            (1.5, TypeError),
            ("1", TypeError),
            (None, TypeError),
            (float("nan"), TypeError),
            (float("inf"), TypeError),
        )
        for tokens, expected in cases:
            with self.subTest(tokens=tokens):
                with self.assertRaises(expected):
                    bucket.allow(tokens)  # type: ignore[arg-type]
                self.assertEqual(bucket.remaining(), 5.0)

    def test_invalid_tokens_do_not_read_the_clock(self) -> None:
        calls = {"count": 0}

        def clock() -> float:
            calls["count"] += 1
            if calls["count"] > 1:
                raise AssertionError("clock read for an invalid token count")
            return 0.0

        bucket = TokenBucket(5, 1.0, clock=clock)
        with self.assertRaises(TypeError):
            bucket.allow(1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.allow(0)
        self.assertEqual(calls["count"], 1)

    def test_later_bad_clock_reading_does_not_consume_tokens(self) -> None:
        clock = ManualClock(0.0)
        bucket = TokenBucket(5, 1.0, clock=clock)
        self.assertTrue(bucket.allow(2))
        clock.now = float("nan")
        with self.assertRaises(ValueError):
            bucket.allow(1)
        with self.assertRaises(ValueError):
            bucket.remaining()
        clock.now = True  # type: ignore[assignment]
        with self.assertRaises(TypeError):
            bucket.remaining()
        clock.now = 0.0
        self.assertEqual(bucket.remaining(), 3.0)
        self.assertTrue(bucket.allow(3))

    def test_unrepresentable_debit_fails_closed(self) -> None:
        # Public construction cannot store this balance. The guard must still
        # deny a debit that float arithmetic would erase.
        clock = ManualClock()
        bucket = TokenBucket(1, 1.0, clock=clock)
        bucket._tokens = float(2**54)  # noqa: SLF001 - regression for the guard
        self.assertFalse(bucket.allow(1))
        self.assertEqual(bucket._tokens, float(2**54))  # noqa: SLF001


class TestDeterministicClock(unittest.TestCase):
    """Injected time, including steps that are not monotonic."""

    def test_refill_follows_the_injected_clock_only(self) -> None:
        clock = ManualClock(10.0)
        bucket = TokenBucket(4, 4.0, clock=clock)
        self.assertTrue(bucket.allow(4))
        clock.advance(0.5)
        self.assertEqual(bucket.remaining(), 2.0)
        self.assertTrue(bucket.allow(2))
        self.assertEqual(bucket.remaining(), 0.0)
        clock.advance(0.25)
        self.assertEqual(bucket.remaining(), 1.0)
        self.assertFalse(bucket.allow(2))
        self.assertEqual(bucket.remaining(), 1.0)

    def test_backward_clock_does_not_mint_tokens(self) -> None:
        clock = ManualClock(100.0)
        bucket = TokenBucket(10, 5.0, clock=clock)
        self.assertTrue(bucket.allow(10))
        clock.now = 50.0
        self.assertEqual(bucket.remaining(), 0.0)
        # Returning to the previous timestamp must not replay that interval.
        clock.now = 100.0
        self.assertEqual(bucket.remaining(), 0.0)
        clock.now = 101.0
        self.assertEqual(bucket.remaining(), 5.0)

    def test_clock_exception_preserves_the_balance(self) -> None:
        class FlakyClock:
            def __init__(self) -> None:
                self.now = 0.0
                self.fail = False

            def __call__(self) -> float:
                if self.fail:
                    raise RuntimeError("clock failed")
                return self.now

        clock = FlakyClock()
        bucket = TokenBucket(10, 1.0, clock=clock)
        self.assertTrue(bucket.allow(3))
        clock.fail = True
        with self.assertRaises(RuntimeError):
            bucket.allow(1)
        with self.assertRaises(RuntimeError):
            bucket.remaining()
        clock.fail = False
        self.assertEqual(bucket.remaining(), 7.0)


class TestConcurrency(unittest.TestCase):
    """Concurrent grants never exceed the balance at a frozen timestamp."""

    def _contend(
        self,
        bucket: TokenBucket,
        *,
        threads: int,
        attempts: int,
        cost: int,
        probe_remaining: bool,
    ) -> int:
        barrier = threading.Barrier(threads)
        granted_by_thread = [0] * threads
        errors: list[BaseException] = []
        errors_lock = threading.Lock()

        def worker(index: int) -> None:
            try:
                barrier.wait(timeout=10)
                granted = 0
                for _ in range(attempts):
                    if probe_remaining:
                        bucket.remaining()
                    if bucket.allow(cost):
                        granted += cost
                granted_by_thread[index] = granted
            except Exception as exc:  # pragma: no cover - surfaced below
                with errors_lock:
                    errors.append(exc)

        workers = []
        for index in range(threads):
            thread = threading.Thread(target=worker, args=(index,), daemon=True)
            workers.append(thread)
            thread.start()
        stuck = False
        for thread in workers:
            thread.join(timeout=15)
            stuck = stuck or thread.is_alive()
        self.assertFalse(stuck, "worker thread did not finish")
        self.assertEqual(errors, [])
        return sum(granted_by_thread)

    def test_concurrent_allows_grant_exactly_capacity(self) -> None:
        for _ in range(10):
            clock = ManualClock()
            capacity = 64
            bucket = TokenBucket(capacity, 1.0, clock=clock)
            granted = self._contend(
                bucket,
                threads=8,
                attempts=40,
                cost=1,
                probe_remaining=False,
            )
            self.assertEqual(granted, capacity)
            self.assertEqual(bucket.remaining(), 0.0)

    def test_concurrent_multi_token_requests(self) -> None:
        for _ in range(5):
            clock = ManualClock()
            capacity = 60
            bucket = TokenBucket(capacity, 3.0, clock=clock)
            granted = self._contend(
                bucket,
                threads=8,
                attempts=10,
                cost=5,
                probe_remaining=False,
            )
            self.assertEqual(granted, capacity)
            self.assertEqual(bucket.remaining(), 0.0)

    def test_concurrent_remaining_does_not_change_the_grant_total(self) -> None:
        clock = ManualClock()
        capacity = 40
        bucket = TokenBucket(capacity, 1.0, clock=clock)
        granted = self._contend(
            bucket,
            threads=8,
            attempts=30,
            cost=1,
            probe_remaining=True,
        )
        self.assertEqual(granted, capacity)
        self.assertEqual(bucket.remaining(), 0.0)

    def test_concurrent_grants_after_a_partial_refill(self) -> None:
        clock = ManualClock()
        bucket = TokenBucket(100, 10.0, clock=clock)
        self.assertTrue(bucket.allow(100))
        clock.advance(2.5)  # Exactly 25 tokens, then time stays put.
        granted = self._contend(
            bucket,
            threads=8,
            attempts=20,
            cost=1,
            probe_remaining=True,
        )
        self.assertEqual(granted, 25)
        self.assertEqual(bucket.remaining(), 0.0)


if __name__ == "__main__":
    unittest.main()
