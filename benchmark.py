import importlib.util
import math
import sys
import unittest

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def load_model(folder):
    path = Path(__file__).resolve().parent / folder / "rate_limiter.py"
    spec = importlib.util.spec_from_file_location("rate_limiter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TokenBucket


class Benchmark(unittest.TestCase):

    def setUp(self):
        self.clock = FakeClock()
        self.bucket = TokenBucket(10, 2.0, clock=self.clock)

    def test_initial_capacity(self):
        self.assertAlmostEqual(self.bucket.remaining(), 10)

    def test_exhaustion(self):
        self.assertTrue(self.bucket.allow(10))
        self.assertFalse(self.bucket.allow())

    def test_partial_refill(self):
        self.bucket.allow(10)
        self.clock.advance(0.25)
        self.assertAlmostEqual(self.bucket.remaining(), 0.5)
        self.assertFalse(self.bucket.allow())

    def test_capacity_limit(self):
        self.bucket.allow(10)
        self.clock.advance(1000)
        self.assertAlmostEqual(self.bucket.remaining(), 10)

    def test_multiple_tokens(self):
        self.assertTrue(self.bucket.allow(4))
        self.assertAlmostEqual(self.bucket.remaining(), 6)

    def test_rejection_preserves_tokens(self):
        self.bucket.allow(8)
        self.assertFalse(self.bucket.allow(3))
        self.assertAlmostEqual(self.bucket.remaining(), 2)

    def test_invalid_capacity(self):
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises((ValueError, TypeError)):
                    TokenBucket(value, 2, clock=self.clock)

    def test_invalid_refill_rate(self):
        for value in (0, -1, math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises((ValueError, TypeError)):
                    TokenBucket(10, value, clock=self.clock)

    def test_invalid_token_count(self):
        for value in (0, -1, math.inf, math.nan, 1.5):
            with self.subTest(value=value):
                with self.assertRaises((ValueError, TypeError)):
                    self.bucket.allow(value)

    def test_concurrency(self):
        bucket = TokenBucket(100, 1, clock=self.clock)
        with ThreadPoolExecutor(max_workers=32) as pool:
            results = list(
                pool.map(lambda _: bucket.allow(), range(1000))
            )

        self.assertEqual(sum(results), 100)
        self.assertAlmostEqual(bucket.remaining(), 0)


if __name__ == "__main__":
    folder = sys.argv.pop(1)
    TokenBucket = load_model(folder)
    unittest.main(verbosity=2)
