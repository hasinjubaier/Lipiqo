"""Configurable LLM provider clients and explicit answer-service exceptions.

Supports OpenAI-compatible endpoints (OpenAI, Groq, local Ollama /v1) and
Google Gemini REST API via environment variables without persisting or logging
secrets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
from urllib.parse import urlparse

import requests

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class AnswerServiceError(Exception):
    """Base operational error for the grounded answering pipeline."""


class InvalidQuestionError(AnswerServiceError, ValueError):
    """Raised when the user question or query arguments are malformed."""


class ConfigurationError(AnswerServiceError):
    """Raised when required LLM provider/model/key settings are missing or invalid."""


class IndexUnavailableError(AnswerServiceError):
    """Raised when the vector/lexical index or chunks corpus is unavailable or stale."""


class ProviderTimeoutError(AnswerServiceError, TimeoutError):
    """Raised when an upstream LLM provider call times out."""


class ProviderError(AnswerServiceError):
    """Raised when an upstream LLM provider fails or returns an HTTP error."""


class MalformedModelOutputError(AnswerServiceError):
    """Raised when the LLM output cannot be parsed into the expected JSON contract."""


class GroundingVerificationError(AnswerServiceError):
    """Raised when the LLM cites unknown IDs or violates Python verification."""


@dataclass(frozen=True)
class LLMConfig:
    """Validated runtime settings for LLM generation."""

    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def safe_summary(self) -> dict[str, Any]:
        """Return non-secret config metadata suitable for diagnostics."""
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_seconds": self.timeout_seconds,
            "has_api_key": bool(self.api_key),
        }


def parse_dotenv_file(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from a local .env file without mutating os.environ."""
    if not env_path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def _is_local_url(url: str) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _redact_secret(text: str, secret: str) -> str:
    if not secret or len(secret) < 4:
        return text
    return text.replace(secret, "[REDACTED]")


def _retry_delay_from_429(resp: Any, attempt: int) -> float:
    """Compute bounded wait seconds from Retry-After header or provider message."""
    headers = getattr(resp, "headers", None) or {}
    retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after is not None:
        try:
            return min(20.0, max(1.0, float(retry_after) + 0.5))
        except (TypeError, ValueError):
            pass
    body_text = str(getattr(resp, "text", "") or "")
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)?", body_text, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if (m.group(2) or "s").lower() == "ms":
            val /= 1000.0
        return min(20.0, max(1.0, val + 0.5))
    return min(20.0, 2.0 * (attempt + 1))


def parse_model_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from model text, allowing single fenced block."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise MalformedModelOutputError("Model returned an empty response.")

    cleaned = raw_text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        # Try extracting the outermost JSON object if extra prose surrounded it.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise MalformedModelOutputError(f"Model output is not valid JSON: {exc.msg}") from exc
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as inner_exc:
            raise MalformedModelOutputError(f"Model output is not valid JSON: {inner_exc.msg}") from inner_exc

    if not isinstance(payload, dict):
        raise MalformedModelOutputError("Model output JSON must be an object.")
    return payload


def _post_with_429_retry(
    post_fn: Callable[..., Any],
    *,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    provider_label: str,
    api_key: str,
    timeout_seconds: float,
    max_429_retries: int = 3,
) -> Any:
    """Execute a JSON POST with bounded backoff retries on HTTP 429 rate limits."""
    resp = None
    for attempt in range(max_429_retries + 1):
        try:
            resp = post_fn(
                url,
                headers=headers,
                json=body,
                timeout=timeout_seconds,
            )
        except requests.Timeout as exc:
            raise ProviderTimeoutError(
                f"LLM provider '{provider_label}' timed out after {timeout_seconds}s."
            ) from exc
        except requests.RequestException as exc:
            msg = _redact_secret(str(exc), api_key)
            raise ProviderError(f"LLM request failed for '{provider_label}': {msg}") from exc

        if getattr(resp, "status_code", 0) == 429 and attempt < max_429_retries:
            time.sleep(_retry_delay_from_429(resp, attempt))
            continue
        break

    assert resp is not None
    if getattr(resp, "status_code", 0) >= 400:
        detail = _redact_secret(str(getattr(resp, "text", ""))[:240], api_key)
        raise ProviderError(
            f"LLM provider '{provider_label}' returned HTTP {resp.status_code}: {detail}"
        )
    return resp


class BaseLLMClient(ABC):
    """Abstract interface for grounded JSON generation."""

    @abstractmethod
    def generate_grounded_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Generate and parse a structured JSON response from prompts."""


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Client for OpenAI, Groq, and local Ollama `/v1/chat/completions` endpoints."""

    def __init__(
        self,
        config: LLMConfig,
        post_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._post = post_fn or requests.post

    def generate_grounded_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        body: dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }

        resp = _post_with_429_retry(
            self._post,
            url=url,
            headers=headers,
            body=body,
            provider_label=self.config.provider,
            api_key=self.config.api_key,
            timeout_seconds=self.config.timeout_seconds,
        )

        try:
            envelope = resp.json()
        except ValueError as exc:
            raise MalformedModelOutputError("LLM endpoint returned non-JSON HTTP response.") from exc

        try:
            content = envelope["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise MalformedModelOutputError("LLM endpoint response missing choices[0].message.content.") from exc

        return parse_model_json(content)


class GeminiLLMClient(BaseLLMClient):
    """Client for Google Gemini `generateContent` REST endpoint."""

    def __init__(
        self,
        config: LLMConfig,
        post_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._post = post_fn or requests.post

    def generate_grounded_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        base = self.config.base_url.rstrip("/")
        model_name = self.config.model.removeprefix("models/")
        url = f"{base}/models/{model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            # Pass key in header rather than URL query string to avoid URL leakage in logs.
            "x-goog-api-key": self.config.api_key,
        }
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }

        resp = _post_with_429_retry(
            self._post,
            url=url,
            headers=headers,
            body=body,
            provider_label="gemini",
            api_key=self.config.api_key,
            timeout_seconds=self.config.timeout_seconds,
        )

        try:
            envelope = resp.json()
        except ValueError as exc:
            raise MalformedModelOutputError("Gemini endpoint returned non-JSON HTTP response.") from exc

        try:
            parts = envelope["candidates"][0]["content"]["parts"]
            text_content = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
        except (KeyError, IndexError, TypeError) as exc:
            raise MalformedModelOutputError("Gemini response missing candidates[0].content.parts.") from exc

        return parse_model_json(text_content)


def resolve_llm_config(
    env: dict[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> LLMConfig:
    """Load and validate LLM configuration from environment and optional `.env`."""
    file_vars = parse_dotenv_file(dotenv_path or (DEFAULT_ROOT / ".env"))
    source_env = dict(os.environ if env is None else env)

    def _get(key: str, fallback_key: str = "") -> str:
        val = source_env.get(key)
        if val is None or not str(val).strip():
            val = file_vars.get(key)
        if (val is None or not str(val).strip()) and fallback_key:
            val = source_env.get(fallback_key) or file_vars.get(fallback_key)
        return (val or "").strip()

    raw_provider = _get("LLM_PROVIDER").lower()
    raw_base_url = _get("LLM_BASE_URL")
    raw_model = _get("LLM_MODEL", "OLLAMA_MODEL")
    raw_timeout = _get("LLM_TIMEOUT_SECONDS") or str(DEFAULT_TIMEOUT_SECONDS)

    try:
        timeout = float(raw_timeout)
    except ValueError as exc:
        raise ConfigurationError(f"Invalid LLM_TIMEOUT_SECONDS value: {raw_timeout!r}") from exc
    if timeout <= 0:
        raise ConfigurationError(f"LLM_TIMEOUT_SECONDS must be positive, got {timeout}.")

    provider = raw_provider
    api_key = _get("LLM_API_KEY")

    if not provider:
        if _get("GEMINI_API_KEY"):
            provider = "gemini"
            api_key = api_key or _get("GEMINI_API_KEY")
        elif _get("GROQ_API_KEY"):
            provider = "groq"
            api_key = api_key or _get("GROQ_API_KEY")
        elif _get("OPENAI_API_KEY"):
            provider = "openai"
            api_key = api_key or _get("OPENAI_API_KEY")
        elif raw_base_url:
            provider = "openai_compatible"
        else:
            raise ConfigurationError(
                "No LLM provider configured. Set LLM_PROVIDER, LLM_MODEL, and LLM_API_KEY "
                "(or LLM_BASE_URL for local Ollama) in environment variables or .env."
            )

    if provider in {"openai", "openai_compatible"}:
        base_url = raw_base_url or DEFAULT_OPENAI_BASE_URL
        api_key = api_key or _get("OPENAI_API_KEY")
        if not api_key and not _is_local_url(base_url):
            raise ConfigurationError(
                f"LLM_API_KEY is required for non-local provider '{provider}' ({base_url})."
            )
    elif provider == "groq":
        base_url = raw_base_url or DEFAULT_GROQ_BASE_URL
        api_key = api_key or _get("GROQ_API_KEY")
        if not api_key:
            raise ConfigurationError("LLM_API_KEY (or GROQ_API_KEY) is required for 'groq'.")
    elif provider == "ollama":
        ollama_host = _get("OLLAMA_HOST")
        default_ollama = (
            f"{ollama_host.rstrip('/')}/v1" if ollama_host else DEFAULT_OLLAMA_BASE_URL
        )
        base_url = raw_base_url or default_ollama
    elif provider == "gemini":
        base_url = raw_base_url or DEFAULT_GEMINI_BASE_URL
        api_key = api_key or _get("GEMINI_API_KEY")
        if not api_key:
            raise ConfigurationError("LLM_API_KEY (or GEMINI_API_KEY) is required for 'gemini'.")
    else:
        raise ConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. Expected one of: openai_compatible, openai, groq, ollama, gemini."
        )

    if not raw_model:
        raise ConfigurationError(
            f"LLM_MODEL must be set when using LLM_PROVIDER='{provider}'."
        )

    return LLMConfig(
        provider=provider,
        model=raw_model,
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout,
    )


def create_llm_client(config: LLMConfig, post_fn: Callable[..., Any] | None = None) -> BaseLLMClient:
    """Instantiate the concrete LLM client matching `config.provider`."""
    if config.provider == "gemini":
        return GeminiLLMClient(config, post_fn=post_fn)
    return OpenAICompatibleLLMClient(config, post_fn=post_fn)


def load_llm_from_env(
    env: dict[str, str] | None = None,
    dotenv_path: Path | None = None,
    post_fn: Callable[..., Any] | None = None,
) -> BaseLLMClient:
    """Resolve config from environment/.env and return a ready LLM client."""
    cfg = resolve_llm_config(env=env, dotenv_path=dotenv_path)
    return create_llm_client(cfg, post_fn=post_fn)
