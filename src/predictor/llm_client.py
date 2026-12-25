"""One client for a frontier API model and a local OpenAI-compatible model.

Temperature is fixed at 0. JSON mode is requested, and turned off for a single
retry when the server rejects ``response_format``. Rate limits and HTTP 5xx
responses sleep and retry with exponential backoff. Token counts from the
response are returned to the runner; they are not logged with the prompt.

Anthropic and Gemini native APIs go through LiteLLM when that package is
installed. OpenAI, Ollama, vLLM, and any other OpenAI-compatible endpoint use
``requests`` directly, which is what the local open-weight path uses
(``http://localhost:11434/v1`` by default).
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger(__name__)

ProviderName = Literal["openai_compatible", "anthropic", "gemini", "litellm"]

# Convenience defaults only. Confirm before a large run and override with
# --input-cost / --output-cost. Unknown models estimate tokens and 0 USD.
KNOWN_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class ModelSpec(BaseModel):
    """Which model to call, and the prices the cost estimator should use."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    kind: Literal["frontier", "local"] = "frontier"
    provider: ProviderName = "openai_compatible"
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    input_usd_per_million: float = Field(default=0.0, ge=0)
    output_usd_per_million: float = Field(default=0.0, ge=0)
    max_output_tokens: int = Field(default=2048, gt=0)
    json_mode: bool = True
    timeout_s: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def _local_base(self) -> ModelSpec:
        if self.kind == "local" and not self.api_base:
            self.api_base = "http://localhost:11434/v1"
        return self


class LLMClientError(Exception):
    """The model call failed and retrying it will not help, or retries are exhausted."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


class RateLimitError(LLMClientError):
    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message, status=429)
        self.retry_after = retry_after


class TransientAPIError(LLMClientError):
    """HTTP 5xx, a dropped connection, or a timeout. Retried with the same backoff as a rate limit."""


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str


class Transport(Protocol):
    def post(self, payload: dict[str, Any], spec: ModelSpec) -> dict[str, Any]: ...


def resolve_model_spec(
    name: str,
    *,
    kind: Literal["frontier", "local"] = "frontier",
    provider: ProviderName = "openai_compatible",
    api_base: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    input_cost: float | None = None,
    output_cost: float | None = None,
    max_output_tokens: int = 2048,
) -> ModelSpec:
    """Build a spec, filling USD prices from ``KNOWN_PRICES`` when not given."""
    lookup = name.split("/", 1)[-1]
    default_in, default_out = KNOWN_PRICES.get(name, KNOWN_PRICES.get(lookup, (0.0, 0.0)))
    return ModelSpec(
        name=name,
        kind=kind,
        provider=provider,
        api_base=api_base,
        api_key_env=api_key_env,
        input_usd_per_million=default_in if input_cost is None else input_cost,
        output_usd_per_million=default_out if output_cost is None else output_cost,
        max_output_tokens=max_output_tokens,
    )


def chat_completions_url(spec: ModelSpec) -> str:
    base = spec.api_base or "https://api.openai.com/v1"
    return base.rstrip("/") + "/chat/completions"


def api_key(spec: ModelSpec) -> str:
    if not spec.api_key_env:
        return ""
    return os.environ.get(spec.api_key_env, "")


def request_headers(spec: ModelSpec) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = api_key(spec)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


class RequestsTransport:
    """POST ``/chat/completions`` and map status codes onto client errors."""

    def post(self, payload: dict[str, Any], spec: ModelSpec) -> dict[str, Any]:
        import requests

        try:
            response = requests.post(
                chat_completions_url(spec),
                json=payload,
                headers=request_headers(spec),
                timeout=spec.timeout_s,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise TransientAPIError(f"{type(exc).__name__}: {exc}") from exc
        if response.status_code == 429:
            raise RateLimitError(
                f"rate limited by {chat_completions_url(spec)}",
                retry_after=parse_retry_after(response.headers),
            )
        if response.status_code >= 500:
            raise TransientAPIError(
                f"HTTP {response.status_code}: {response.text[:500]}",
                status=response.status_code,
            )
        if response.status_code >= 400:
            raise LLMClientError(
                f"HTTP {response.status_code}: {response.text[:500]}",
                status=response.status_code,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMClientError("model response was not JSON", status=response.status_code) from exc
        if not isinstance(body, dict):
            raise LLMClientError("model response JSON was not an object", status=response.status_code)
        return body


class LLMClient:
    """Sync and async completions. ``temperature`` is 0 unless the model rejects any value but its
    default, which is logged once."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 5,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.spec = spec
        self.transport = transport or RequestsTransport()
        self.sleep = sleep
        self.max_attempts = max_attempts
        # OpenAI's newer models take max_completion_tokens instead of max_tokens, and some accept only
        # the default temperature. Learned from the first rejection, then kept for this client.
        self.token_param = "max_tokens"
        self.send_temperature = True

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        instance_id: str | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        if self.spec.provider in {"anthropic", "gemini", "litellm"}:
            body = self._complete_litellm(messages)
        else:
            body = self._complete_http(messages)
        response = _response_from_body(body, self.spec, time.perf_counter() - started)
        log.info(
            "llm instance=%s model=%s prompt_tokens=%d completion_tokens=%d latency=%.2fs",
            instance_id or "-",
            response.model,
            response.prompt_tokens,
            response.completion_tokens,
            response.latency_s,
        )
        return response

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        instance_id: str | None = None,
    ) -> LLMResponse:
        import asyncio

        return await asyncio.to_thread(self.complete, messages, instance_id=instance_id)

    def _payload(self, messages: list[dict[str, str]], *, json_mode: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.spec.name, "messages": messages,
                                   self.token_param: self.spec.max_output_tokens}
        if self.send_temperature:
            payload["temperature"] = 0
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _complete_http(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        json_mode = self.spec.json_mode
        for _ in range(4):
            payload = self._payload(messages, json_mode=json_mode)
            try:
                return self._with_backoff(lambda: self.transport.post(payload, self.spec))
            except LLMClientError as exc:
                text = str(exc).lower()
                if exc.status != 400:
                    raise
                # Decide on what this request sent: a parallel request may have changed the flags already.
                if "max_completion_tokens" in text and "max_tokens" in payload:
                    if self.token_param == "max_tokens":
                        log.info("server wants max_completion_tokens; using it from now on")
                    self.token_param = "max_completion_tokens"
                elif "temperature" in text and "temperature" in payload:
                    if self.send_temperature:
                        log.warning("model %s rejects temperature 0; using its default temperature", self.spec.name)
                    log.warning("model %s rejects temperature 0; using its default temperature", self.spec.name)
                    self.send_temperature = False
                elif payload.get("response_format") and "response_format" in text:
                    log.info("server rejected response_format; retrying with JSON mode off")
                    json_mode = False
                else:
                    raise
        raise LLMClientError("the server kept rejecting the request parameters", status=400)

    def _complete_litellm(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        try:
            import litellm
        except ImportError as exc:
            raise LLMClientError(
                "This provider calls the model through litellm. Install it with "
                "`pip install litellm`, or point --api-base at an OpenAI-compatible "
                "endpoint and use --provider openai_compatible."
            ) from exc

        def call() -> dict[str, Any]:
            kwargs: dict[str, Any] = {
                "model": self.spec.name,
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.spec.max_output_tokens,
            }
            if self.spec.json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if self.spec.api_base:
                kwargs["api_base"] = self.spec.api_base
            key = api_key(self.spec)
            if key:
                kwargs["api_key"] = key
            try:
                raw = litellm.completion(**kwargs)
            except Exception as exc:
                raise _from_litellm(exc) from exc
            return _litellm_body(raw)

        return self._with_backoff(call)

    def _with_backoff(self, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        delay = 1.0
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                return fn()
            except (RateLimitError, TransientAPIError) as exc:
                last = exc
                if attempt + 1 >= self.max_attempts:
                    raise
                wait = delay
                if isinstance(exc, RateLimitError) and exc.retry_after is not None:
                    wait = exc.retry_after
                log.warning(
                    "llm backoff %.1fs after %s (attempt %d/%d)",
                    wait,
                    type(exc).__name__,
                    attempt + 1,
                    self.max_attempts,
                )
                self.sleep(wait)
                delay = min(delay * 2, 60.0)
        assert last is not None
        raise last


def _from_litellm(exc: Exception) -> LLMClientError:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status == 429 or "RateLimit" in name:
        return RateLimitError(str(exc), retry_after=None)
    if isinstance(status, int) and status >= 500:
        return TransientAPIError(str(exc), status=status)
    return LLMClientError(str(exc), status=status if isinstance(status, int) else None)


def _litellm_body(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "model_dump"):
        dumped = raw.model_dump()
        if isinstance(dumped, dict):
            return dumped
    content = raw.choices[0].message.content
    usage = getattr(raw, "usage", None)
    return {
        "model": getattr(raw, "model", "") or "",
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        },
    }


def _response_from_body(body: dict[str, Any], spec: ModelSpec, latency_s: float) -> LLMResponse:
    content = _message_content(body)
    usage = body.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    completion = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    model = body.get("model") or spec.name
    return LLMResponse(
        content=content,
        prompt_tokens=int(prompt),
        completion_tokens=int(completion),
        latency_s=latency_s,
        model=str(model),
    )


def _message_content(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        raise LLMClientError("model response had no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise LLMClientError("model response had empty content")
    return content
