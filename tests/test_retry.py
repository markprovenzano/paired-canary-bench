"""Offline retry, Retry-After, and request pacing helpers."""

from __future__ import annotations

import unittest
import urllib.error
from email.message import Message

from paired_canary_bench.retry import (
    RequestPacer,
    backoff_seconds,
    is_retryable_exception,
    is_retryable_status,
    parse_retry_after_seconds,
    retry_delay_seconds,
)


class RetryHelperTests(unittest.TestCase):
    """Verify bounded retry classification, delays, and pacing."""

    def test_retryable_statuses_and_client_errors(self) -> None:
        self.assertTrue(is_retryable_status(429))
        self.assertTrue(is_retryable_status(503))
        self.assertFalse(is_retryable_status(400))
        self.assertFalse(is_retryable_status(401))
        self.assertFalse(is_retryable_status(403))
        self.assertFalse(is_retryable_status(404))
        self.assertFalse(is_retryable_status(200))

    def test_retryable_timeout_and_http_errors(self) -> None:
        self.assertTrue(is_retryable_exception(TimeoutError("slow")))
        self.assertTrue(is_retryable_exception(ConnectionError("down")))
        self.assertFalse(is_retryable_exception(ValueError("bad payload")))
        headers = Message()
        http_404 = urllib.error.HTTPError(
            "https://example.test/v1", 404, "missing", hdrs=headers, fp=None
        )
        http_429 = urllib.error.HTTPError(
            "https://example.test/v1", 429, "slow down", hdrs=headers, fp=None
        )
        self.assertFalse(is_retryable_exception(http_404))
        self.assertTrue(is_retryable_exception(http_429))

    def test_retry_after_numeric_clamp_and_backoff(self) -> None:
        self.assertEqual(parse_retry_after_seconds({"Retry-After": "2"}), 2.0)
        self.assertEqual(parse_retry_after_seconds({"retry-after": "999"}), 30.0)
        self.assertEqual(parse_retry_after_seconds({"Retry-After": "-4"}), 0.0)
        self.assertIsNone(
            parse_retry_after_seconds({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
        )
        self.assertIsNone(parse_retry_after_seconds({}))
        self.assertEqual(retry_delay_seconds(0, {"Retry-After": "1.5"}), 1.5)
        self.assertEqual(retry_delay_seconds(0, {}), backoff_seconds(0))
        self.assertEqual(backoff_seconds(0), 0.5)
        self.assertEqual(backoff_seconds(8), 30.0)

    def test_request_pacer_skips_first_call(self) -> None:
        sleeps: list[float] = []
        pacer = RequestPacer(250, sleeps.append)
        pacer.wait()
        pacer.wait()
        pacer.wait()
        self.assertEqual(sleeps, [0.25, 0.25])
        idle = RequestPacer(0, sleeps.append)
        idle.wait()
        idle.wait()
        self.assertEqual(sleeps, [0.25, 0.25])
