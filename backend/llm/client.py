"""LLM explainer client — Groq OpenAI-compatible Chat Completions API.

All settings (`LLM_PROVIDER`, `GROQ_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`,
`LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT`, `LLM_MAX_RETRIES`,
`LLM_REASONING_EFFORT`) are loaded centrally from the root `.env` via
`backend.llm.config`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Optional

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)

from .config import LLMConfig, load_llm_config, supports_reasoning_effort
from .prompts import BASE_SYSTEM, INITIAL_USER_PROMPT, render_evidence_block

logger = logging.getLogger("fraudgraph.llm.client")


def _sanitize_error(text: str, api_key: Optional[str]) -> str:
    if api_key and api_key in text:
        text = text.replace(api_key, "[REDACTED]")
    return text


def _extract_status_detail(exc: APIStatusError) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, str) and body.strip():
        return body.strip()
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if body.get("message"):
            return str(body["message"])
    return exc.message


def _classify_status_error(
    exc: APIStatusError,
    model_id: str,
    api_key: Optional[str],
) -> tuple[str, str]:
    status = exc.status_code
    detail = _sanitize_error(_extract_status_detail(exc), api_key)

    if status == 401 or isinstance(exc, AuthenticationError):
        return (
            "invalid_token",
            "Groq authentication failed (401). Verify that GROQ_API_KEY is valid and active.",
        )
    if status == 402:
        return (
            "insufficient_credits",
            f"Groq billing or quota limit reached (402): {detail}",
        )
    if status == 403 or isinstance(exc, PermissionDeniedError):
        return (
            "unauthorized_provider",
            f"Access denied by Groq (403) for model '{model_id}': {detail}",
        )
    if status == 404 or isinstance(exc, NotFoundError):
        return (
            "model_not_found",
            f"Model '{model_id}' was not found or is unavailable on Groq (404): {detail}",
        )
    if status in (400, 422) or isinstance(exc, (BadRequestError, UnprocessableEntityError)):
        return (
            "unsupported_parameters",
            f"Groq rejected request parameters for '{model_id}' ({status}): {detail}",
        )
    if status == 429 or isinstance(exc, RateLimitError):
        return (
            "rate_limit",
            f"Groq rate limit reached (429) for '{model_id}'. Please wait a moment and try again.",
        )
    if status >= 500:
        return (
            "provider_unavailable",
            f"Groq service error ({status}) for '{model_id}'. Please retry shortly.",
        )
    return ("provider_error", f"Groq API error ({status}): {detail}")


def build_system_message(evidence: dict) -> str:
    return BASE_SYSTEM + "\n\n" + render_evidence_block(evidence)


def initial_messages() -> list[dict]:
    return [{"role": "user", "content": INITIAL_USER_PROMPT}]


def build_completion_kwargs(cfg: LLMConfig, full_messages: list[dict]) -> dict[str, Any]:
    """Build Chat Completions parameters compatible with the configured Groq model."""
    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "messages": full_messages,
        "max_completion_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if supports_reasoning_effort(cfg.model):
        kwargs["reasoning_effort"] = cfg.reasoning_effort
    return kwargs


async def stream_explanation(
    evidence: dict,
    messages: list[dict],
    *,
    model: Optional[str] = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield SSE-shaped events. Errors are yielded as {type:'error', code, message}."""
    try:
        cfg = load_llm_config(model_override=model)
    except ValueError as exc:
        logger.warning("LLM configuration error: %s", exc)
        yield {
            "type": "error",
            "code": "configuration_error",
            "message": str(exc),
        }
        return

    if not cfg.api_key:
        logger.warning("GROQ_API_KEY is missing; /api/explain cannot stream.")
        yield {
            "type": "error",
            "code": "missing_token",
            "message": (
                "Missing GROQ_API_KEY environment variable. "
                "Add GROQ_API_KEY=gsk_... to your root .env file to enable LLM explanations."
            ),
        }
        return

    client = AsyncOpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        timeout=cfg.timeout,
        max_retries=cfg.max_retries,
    )

    full_messages = [
        {"role": "system", "content": build_system_message(evidence)},
        *messages,
    ]
    kwargs = build_completion_kwargs(cfg, full_messages)

    emitted_chars = 0
    stream = None
    try:
        logger.info(
            "Starting Groq explanation stream (provider=%s, model=%s, max_completion_tokens=%d)",
            cfg.provider,
            cfg.model,
            cfg.max_tokens,
        )
        stream = await client.chat.completions.create(**kwargs)

        usage = None
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None) if delta else None
            if content:
                emitted_chars += len(content)
                yield {"type": "text", "content": content}

        if emitted_chars == 0:
            logger.warning("Groq model %s returned an empty response.", cfg.model)
            yield {
                "type": "error",
                "code": "empty_response",
                "message": f"Model '{cfg.model}' returned an empty response. Please try again.",
            }
            return

        yield {
            "type": "done",
            "model": cfg.model,
            "usage": {
                "input_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                "output_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            },
        }

    except asyncio.CancelledError:
        logger.info("Groq explanation stream cancelled by client.")
        if stream is not None and hasattr(stream, "close"):
            try:
                await stream.close()
            except Exception:
                pass
        return
    except RateLimitError as exc:
        code, msg = _classify_status_error(exc, cfg.model, cfg.api_key)
        logger.warning("Groq rate limit (%s): %s", cfg.model, msg)
        yield {"type": "error", "code": code, "message": msg}
    except APIStatusError as exc:
        code, msg = _classify_status_error(exc, cfg.model, cfg.api_key)
        logger.warning("Groq APIStatusError (%s, code=%s): %s", cfg.model, code, msg)
        yield {"type": "error", "code": code, "message": msg}
    except APITimeoutError:
        logger.warning("Groq request timed out after %.1fs (model=%s).", cfg.timeout, cfg.model)
        yield {
            "type": "error",
            "code": "timeout",
            "message": f"Groq request to '{cfg.model}' timed out after {int(cfg.timeout)}s. Please try again.",
        }
    except APIConnectionError as exc:
        detail = _sanitize_error(str(exc), cfg.api_key)
        logger.warning("Groq connection error: %s", detail)
        yield {
            "type": "error",
            "code": "connection_error",
            "message": f"Could not connect to Groq API: {detail}",
        }
    except APIError as exc:
        detail = _sanitize_error(str(getattr(exc, "message", exc)), cfg.api_key)
        code = "stream_interrupted" if emitted_chars > 0 else "provider_error"
        logger.warning("Groq APIError (code=%s): %s", code, detail)
        yield {"type": "error", "code": code, "message": f"Groq API error: {detail}"}
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        detail = _sanitize_error(f"{type(exc).__name__}: {exc}", cfg.api_key)
        code = "stream_interrupted" if emitted_chars > 0 else "malformed_response"
        logger.warning("Malformed Groq response (code=%s): %s", code, detail)
        yield {"type": "error", "code": code, "message": f"Malformed response from Groq ({detail})."}
    except Exception as exc:  # noqa: BLE001
        detail = _sanitize_error(f"{type(exc).__name__}: {exc}", cfg.api_key)
        code = "stream_interrupted" if emitted_chars > 0 else "unexpected_error"
        logger.error("Unexpected Groq client error (code=%s): %s", code, detail)
        yield {"type": "error", "code": code, "message": f"Unexpected error: {detail}"}
    finally:
        await client.close()
