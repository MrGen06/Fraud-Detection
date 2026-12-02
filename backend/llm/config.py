"""Centralized LLM configuration loaded from the project root `.env`."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger("fraudgraph.llm.config")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

SUPPORTED_PROVIDERS = {"groq"}
SUPPORTED_REASONING_EFFORTS = {"low", "medium", "high"}

_ENV_LOADED = False


def load_root_env(*, force: bool = False) -> Path:
    """Load the root `.env` file reliably regardless of current working directory.

    Uses `override=False` so process-level environment variables (e.g. in tests
    or production deployments) take precedence over `.env`.
    """
    global _ENV_LOADED
    if not _ENV_LOADED or force:
        if ENV_PATH.exists():
            load_dotenv(ENV_PATH, override=False)
        _ENV_LOADED = True
    return ENV_PATH


def supports_reasoning_effort(model_id: str) -> bool:
    """Return True if the selected Groq model supports `reasoning_effort`."""
    return "gpt-oss" in model_id.lower()


def _parse_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw!r}: expected an integer.") from exc
    if val < minimum:
        raise ValueError(f"Invalid {name}={val}: must be >= {minimum}.")
    return val


def _parse_float(name: str, default: float, *, minimum: float, maximum: Optional[float] = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw!r}: expected a number.") from exc
    if val < minimum or (maximum is not None and val > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"Invalid {name}={val}: must be {bound}.")
    return val


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    api_key: Optional[str]
    base_url: str
    model: str
    max_tokens: int
    temperature: float
    timeout: float
    max_retries: int
    reasoning_effort: str


def load_llm_config(*, model_override: Optional[str] = None) -> LLMConfig:
    """Load and validate all LLM settings from root `.env` / environment."""
    load_root_env()

    provider = (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. Supported providers: {sorted(SUPPORTED_PROVIDERS)}."
        )

    api_key = (os.getenv("GROQ_API_KEY") or "").strip() or None
    base_url = (os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip()
    if not base_url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid LLM_BASE_URL={base_url!r}: must start with http:// or https://.")

    model = (model_override or os.getenv("LLM_MODEL") or "openai/gpt-oss-120b").strip()
    if not model:
        raise ValueError("LLM_MODEL must not be empty.")

    max_tokens = _parse_int("LLM_MAX_TOKENS", 2048, minimum=1)
    temperature = _parse_float("LLM_TEMPERATURE", 0.2, minimum=0.0, maximum=2.0)
    timeout = _parse_float("LLM_TIMEOUT", 60.0, minimum=1.0)
    max_retries = _parse_int("LLM_MAX_RETRIES", 0, minimum=0)

    reasoning_effort = (os.getenv("LLM_REASONING_EFFORT") or "medium").strip().lower()
    if reasoning_effort not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid LLM_REASONING_EFFORT={reasoning_effort!r}. "
            f"Expected one of: {sorted(SUPPORTED_REASONING_EFFORTS)}."
        )

    return LLMConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        reasoning_effort=reasoning_effort,
    )
