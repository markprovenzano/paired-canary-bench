"""HTTP transport, mock completions, and secret redaction."""

from __future__ import annotations

import json
import os
import unittest
import urllib.request

from helpers import synth_api_key, synth_org_id, valid_verdict
from paired_canary_bench.transport import (
    chat_completions_url,
    complete_chat,
    redact_payload,
    redact_text,
    resolve_api_key,
)


class TransportTests(unittest.TestCase):
    """Verify URL normalization, mock chat calls, and redaction."""

    def test_chat_url_normalization(self) -> None:
        self.assertEqual(
            chat_completions_url("http://localhost:11434/v1"),
            "http://localhost:11434/v1/chat/completions",
        )
        self.assertEqual(
            chat_completions_url("https://example.test/v1/chat/completions"),
            "https://example.test/v1/chat/completions",
        )

    def test_redacts_bearer_key_and_org_id(self) -> None:
        key = synth_api_key()
        org = synth_org_id()
        raw = f"Authorization Bearer {key} tenant {org}"
        redacted = redact_text(raw, extra_secrets=(key,))
        self.assertNotIn(key, redacted)
        self.assertNotIn(org, redacted)
        nested = redact_payload({"error": raw, "items": [org]}, extra_secrets=(key,))
        dumped = json.dumps(nested)
        self.assertNotIn(key, dumped)
        self.assertNotIn(org, dumped)

    def test_resolve_api_key_reads_named_env(self) -> None:
        env_name = "PAIRED_CANARY_SYNTH_KEY"
        os.environ[env_name] = synth_api_key()
        try:
            self.assertEqual(resolve_api_key(env_name), synth_api_key())
        finally:
            os.environ.pop(env_name, None)

    def test_missing_api_key_env_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_api_key("PAIRED_CANARY_MISSING_KEY")

    def test_complete_chat_uses_mock_transport_and_user_agent(self) -> None:
        seen: dict[str, str] = {}

        def fake_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            seen["timeout"] = str(timeout)
            seen["ua"] = request.get_header("User-agent") or ""
            body = {
                "choices": [{"message": {"content": json.dumps(valid_verdict())}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 22},
            }
            return 200, json.dumps(body)

        result = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            api_key=synth_api_key(),
            timeout_seconds=12.5,
            http_transport=fake_http,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["output_tokens"], 22)
        self.assertEqual(result["reasoning_text"], "")
        self.assertIsNone(result["finish_reason"])
        self.assertIn("paired-canary-bench/", seen["ua"])
        self.assertNotIn("Python-urllib", seen["ua"])

    def test_reasoning_and_reasoning_content_are_extracted_and_redacted(self) -> None:
        key = synth_api_key()
        org = synth_org_id()

        def fake_reasoning(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(valid_verdict()),
                            "reasoning": f"Check tenant {org} with {key}",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6},
            }
            return 200, json.dumps(body)

        reasoned = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            api_key=key,
            http_transport=fake_reasoning,
        )
        self.assertTrue(reasoned["ok"])
        self.assertIn("[redacted]", reasoned["reasoning_text"])
        self.assertNotIn(key, reasoned["reasoning_text"])
        self.assertNotIn(org, reasoned["reasoning_text"])

        def fake_reasoning_content(
            request: urllib.request.Request, timeout: float
        ) -> tuple[int, str]:
            del request, timeout
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(valid_verdict()),
                            "reasoning_content": f"Trace for {org}",
                        }
                    }
                ]
            }
            return 200, json.dumps(body)

        traced = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            api_key=key,
            http_transport=fake_reasoning_content,
        )
        self.assertTrue(traced["ok"])
        self.assertIn("[redacted]", traced["reasoning_text"])
        self.assertNotIn(org, traced["reasoning_text"])

    def test_http_error_body_is_redacted(self) -> None:
        key = synth_api_key()
        org = synth_org_id()

        def fake_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            return 401, f"invalid key {key} for {org}"

        result = complete_chat(
            endpoint="https://example.test/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            api_key=key,
            http_transport=fake_http,
        )
        self.assertFalse(result["ok"])
        self.assertIsNone(result["finish_reason"])
        self.assertNotIn(key, str(result["error"]))
        self.assertNotIn(org, str(result["error"]))

    def test_complete_chat_extracts_finish_reason(self) -> None:
        def fake_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            body = {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": json.dumps(valid_verdict())[:-1]},
                    }
                ]
            }
            return 200, json.dumps(body)

        result = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=fake_http,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["finish_reason"], "length")

        def empty_reason(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            body = {
                "choices": [
                    {
                        "finish_reason": "",
                        "message": {"content": json.dumps(valid_verdict())},
                    }
                ]
            }
            return 200, json.dumps(body)

        empty = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=empty_reason,
        )
        self.assertTrue(empty["ok"])
        self.assertIsNone(empty["finish_reason"])

    def test_complete_chat_includes_max_tokens_only_when_provided(self) -> None:
        seen: dict[str, object] = {}

        def fake_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del timeout
            raw = request.data if isinstance(request.data, bytes | bytearray) else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            seen["payload"] = payload
            body = {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(valid_verdict())},
                    }
                ]
            }
            return 200, json.dumps(body)

        omitted = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=fake_http,
        )
        self.assertTrue(omitted["ok"])
        self.assertEqual(omitted["finish_reason"], "stop")
        omitted_payload = seen["payload"]
        self.assertIsInstance(omitted_payload, dict)
        assert isinstance(omitted_payload, dict)
        self.assertNotIn("max_tokens", omitted_payload)

        capped = complete_chat(
            endpoint="http://localhost:11434/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=fake_http,
            max_tokens=256,
        )
        self.assertTrue(capped["ok"])
        capped_payload = seen["payload"]
        self.assertIsInstance(capped_payload, dict)
        assert isinstance(capped_payload, dict)
        self.assertEqual(capped_payload.get("max_tokens"), 256)

    def test_429_retry_after_succeeds_on_second_attempt(self) -> None:
        calls = {"count": 0}
        sleeps: list[float] = []

        def fake_http(
            request: urllib.request.Request, timeout: float
        ) -> tuple[int, str, dict[str, str]]:
            del request, timeout
            calls["count"] += 1
            if calls["count"] == 1:
                return 429, "rate limited", {"Retry-After": "2"}
            body = {
                "choices": [{"message": {"content": json.dumps(valid_verdict())}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
            }
            return 200, json.dumps(body), {}

        result = complete_chat(
            endpoint="https://example.test/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=fake_http,
            max_retries=2,
            sleep_fn=sleeps.append,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(calls["count"], 2)
        self.assertEqual(sleeps, [2.0])

    def test_404_fails_fast_without_retries(self) -> None:
        calls = {"count": 0}
        sleeps: list[float] = []

        def fake_http(request: urllib.request.Request, timeout: float) -> tuple[int, str]:
            del request, timeout
            calls["count"] += 1
            return 404, "missing model"

        result = complete_chat(
            endpoint="https://example.test/v1",
            model="synth-model",
            system_instruction="Return JSON.",
            user_prompt="Review this diff.",
            http_transport=fake_http,
            max_retries=2,
            sleep_fn=sleeps.append,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 404)
        self.assertEqual(calls["count"], 1)
        self.assertEqual(sleeps, [])
