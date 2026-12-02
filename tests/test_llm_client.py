"""Unit tests for centralized Groq LLM config and client streaming/error handling."""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openai import (
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.llm import client as llm_client  # noqa: E402
from backend.llm import config as llm_config  # noqa: E402


SAMPLE_EVIDENCE = {
    "transaction": {
        "amount": 150.0,
        "product": "C",
        "card_network": "visa",
        "card_type": "credit",
        "verdict": "FRAUD",
        "fraud_probability": 0.91,
        "decision_threshold": 0.805,
    },
    "entities": {
        "device": {
            "present": True,
            "value": "SM-A300H",
            "known": True,
            "txn_count": 15,
            "fraud_rate": 1.0,
            "fraud_count": 15,
            "severity": "high",
        },
        "card": {"present": False, "value": None, "known": False},
        "address": {"present": False, "value": None, "known": False},
        "email_domain": {"present": False, "value": None, "known": False},
    },
    "relationships": [
        {
            "type": "HAS_DEVICE",
            "target_label": "Device",
            "target_value": "SM-A300H",
            "connected": True,
            "known_in_graph": True,
        },
    ],
    "peers": {},
    "amount_context": {
        "value": 150.0,
        "percentile": 0.72,
        "mean": 135.0,
        "median": 68.0,
        "p95": 450.0,
        "p99": 1100.0,
        "max": 5000.0,
    },
    "population": {"total_transactions": 40000, "fraud_rate_overall": 0.035},
}


def _collect(coro_gen):
    async def _run():
        return [ev async for ev in coro_gen]
    return asyncio.run(_run())


def _make_status_error(cls, status_code: int, body):
    req = MagicMock()
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.request = req
    return cls(message=f"Error code: {status_code}", response=resp, body=body)


class _AsyncChunkStream:
    def __init__(self, chunks, fail_after=None):
        self._chunks = list(chunks)
        self._idx = 0
        self._fail_after = fail_after

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._fail_after is not None and self._idx >= self._fail_after:
            raise RuntimeError("socket closed mid-stream")
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        c = self._chunks[self._idx]
        self._idx += 1
        return c

    async def close(self):
        return None


class TestLLMConfig(unittest.TestCase):
    def test_root_env_path_independent_of_cwd(self):
        orig_cwd = os.getcwd()
        try:
            os.chdir(str(ROOT / "backend"))
            env_path = llm_config.load_root_env(force=True)
            self.assertEqual(env_path.resolve(), (ROOT / ".env").resolve())
        finally:
            os.chdir(orig_cwd)

    def test_dynamic_env_settings_loaded(self):
        env_overrides = {
            "LLM_PROVIDER": "groq",
            "GROQ_API_KEY": "gsk_test_123",
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_MODEL": "openai/gpt-oss-120b",
            "LLM_MAX_TOKENS": "1024",
            "LLM_TEMPERATURE": "0.35",
            "LLM_TIMEOUT": "45",
            "LLM_MAX_RETRIES": "2",
            "LLM_REASONING_EFFORT": "high",
        }
        with patch.dict(os.environ, env_overrides, clear=False):
            cfg = llm_config.load_llm_config()
        self.assertEqual(cfg.provider, "groq")
        self.assertEqual(cfg.api_key, "gsk_test_123")
        self.assertEqual(cfg.base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(cfg.model, "openai/gpt-oss-120b")
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertAlmostEqual(cfg.temperature, 0.35)
        self.assertAlmostEqual(cfg.timeout, 45.0)
        self.assertEqual(cfg.max_retries, 2)
        self.assertEqual(cfg.reasoning_effort, "high")

    def test_gpt_oss_vs_non_gpt_oss_parameters(self):
        with patch.dict(os.environ, {"LLM_MODEL": "openai/gpt-oss-120b", "LLM_REASONING_EFFORT": "low"}, clear=False):
            cfg_oss = llm_config.load_llm_config()
            kw_oss = llm_client.build_completion_kwargs(cfg_oss, [{"role": "user", "content": "hi"}])
        self.assertEqual(kw_oss["reasoning_effort"], "low")
        self.assertIn("max_completion_tokens", kw_oss)
        self.assertNotIn("max_tokens", kw_oss)

        with patch.dict(os.environ, {"LLM_MODEL": "llama-3.3-70b-versatile"}, clear=False):
            cfg_llama = llm_config.load_llm_config()
            kw_llama = llm_client.build_completion_kwargs(cfg_llama, [{"role": "user", "content": "hi"}])
        self.assertNotIn("reasoning_effort", kw_llama)
        self.assertIn("max_completion_tokens", kw_llama)

    def test_invalid_reasoning_effort_raises(self):
        with patch.dict(os.environ, {"LLM_REASONING_EFFORT": "extreme"}, clear=False):
            with self.assertRaises(ValueError):
                llm_config.load_llm_config()


class TestGroqClient(unittest.TestCase):
    def test_missing_api_key_returns_structured_error(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "error")
        self.assertEqual(events[0]["code"], "missing_token")

    def test_invalid_api_key_401_redacts_secret(self):
        err = _make_status_error(AuthenticationError, 401, {"error": {"message": "Invalid API Key gsk_secret123"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_secret123"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["type"], "error")
        self.assertEqual(events[0]["code"], "invalid_token")
        self.assertNotIn("gsk_secret123", events[0]["message"])

    def test_billing_402(self):
        err = _make_status_error(APIStatusError, 402, {"error": {"message": "Billing limit reached"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "insufficient_credits")
        self.assertIn("Billing limit reached", events[0]["message"])

    def test_unauthorized_403(self):
        err = _make_status_error(PermissionDeniedError, 403, {"error": {"message": "Forbidden"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "unauthorized_provider")

    def test_model_not_found_404(self):
        err = _make_status_error(NotFoundError, 404, {"error": {"message": "Model not found"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "model_not_found")

    def test_unsupported_parameters_400(self):
        err = _make_status_error(BadRequestError, 400, {"error": {"message": "reasoning_effort unsupported"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "unsupported_parameters")

    def test_rate_limit_429(self):
        err = _make_status_error(RateLimitError, 429, {"error": {"message": "Too many requests"}})
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "rate_limit")

    def test_provider_unavailable_503(self):
        err = _make_status_error(APIStatusError, 503, "Service Unavailable")
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=err)
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "provider_unavailable")

    def test_timeout_and_connection_errors(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=APITimeoutError(request=MagicMock()))
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "timeout")

        mock_client2 = MagicMock()
        mock_client2.chat.completions.create = AsyncMock(side_effect=APIConnectionError(request=MagicMock()))
        mock_client2.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client2):
                events2 = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events2[0]["code"], "connection_error")

    def test_empty_response(self):
        chunks = [SimpleNamespace(choices=[], usage=None)]
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_AsyncChunkStream(chunks))
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual(events[0]["code"], "empty_response")

    def test_streaming_utf8_success_and_interruption(self):
        c1 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Flagged as **FRAUD** — "))], usage=None)
        c2 = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="91.0% ≥ 80.5% ✅"))], usage=None)
        c3 = SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=109, completion_tokens=284))

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_AsyncChunkStream([c1, c2, c3]))
        mock_client.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client):
                events = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual([e["type"] for e in events], ["text", "text", "done"])
        self.assertEqual(events[1]["content"], "91.0% ≥ 80.5% ✅")
        self.assertEqual(events[2]["usage"], {"input_tokens": 109, "output_tokens": 284})

        # Mid-stream interruption preserves emitted text and yields stream_interrupted
        mock_client2 = MagicMock()
        mock_client2.chat.completions.create = AsyncMock(return_value=_AsyncChunkStream([c1, c2], fail_after=1))
        mock_client2.close = AsyncMock()
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}, clear=False):
            with patch.object(llm_client, "AsyncOpenAI", return_value=mock_client2):
                events2 = _collect(llm_client.stream_explanation(SAMPLE_EVIDENCE, llm_client.initial_messages()))
        self.assertEqual([e["type"] for e in events2], ["text", "error"])
        self.assertEqual(events2[1]["code"], "stream_interrupted")


if __name__ == "__main__":
    unittest.main(verbosity=2)
