import pytest

from predictor.llm_client import (
    LLMClient,
    LLMClientError,
    ModelSpec,
    RateLimitError,
    TransientAPIError,
    chat_completions_url,
    parse_retry_after,
    request_headers,
    resolve_model_spec,
)


class FakeTransport:
    def __init__(self, events):
        self.events = list(events)
        self.payloads = []

    def post(self, payload, spec):
        self.payloads.append(payload)
        event = self.events.pop(0)
        if isinstance(event, Exception):
            raise event
        return event


def _body(content: str = '{"prediction": "no_reopen"}') -> dict:
    return {
        "model": "gpt-test",
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }


def test_temperature_is_zero_and_json_mode_is_requested():
    transport = FakeTransport([_body()])
    client = LLMClient(ModelSpec(name="gpt-test"), transport=transport, max_attempts=2)
    response = client.complete([{"role": "user", "content": "hi"}], instance_id="inst")
    assert transport.payloads[0]["temperature"] == 0
    assert transport.payloads[0]["response_format"] == {"type": "json_object"}
    assert response.prompt_tokens == 5
    assert response.completion_tokens == 7
    assert response.model == "gpt-test"
    assert response.content.startswith("{")


def test_rate_limit_backs_off_then_succeeds_and_stops_when_exhausted():
    sleeps: list[float] = []
    transport = FakeTransport([RateLimitError("slow", retry_after=0.0), _body()])
    client = LLMClient(ModelSpec(name="gpt-test"), transport=transport, sleep=sleeps.append, max_attempts=3)
    response = client.complete([{"role": "user", "content": "hi"}])
    assert sleeps == [0.0]
    assert response.completion_tokens == 7

    sleeps.clear()
    transport = FakeTransport([RateLimitError("slow", retry_after=0.0) for _ in range(3)])
    client = LLMClient(ModelSpec(name="gpt-test"), transport=transport, sleep=sleeps.append, max_attempts=3)
    with pytest.raises(RateLimitError):
        client.complete([{"role": "user", "content": "hi"}])
    assert sleeps == [0.0, 0.0]


def test_server_error_is_retried_and_rejected_json_mode_is_turned_off():
    sleeps: list[float] = []
    transport = FakeTransport([TransientAPIError("down", status=503), _body()])
    client = LLMClient(ModelSpec(name="gpt-test"), transport=transport, sleep=sleeps.append, max_attempts=3)
    assert client.complete([{"role": "user", "content": "hi"}]).prompt_tokens == 5
    assert sleeps == [1.0]

    transport = FakeTransport(
        [LLMClientError("unknown parameter response_format", status=400), _body()]
    )
    client = LLMClient(ModelSpec(name="gpt-test"), transport=transport, max_attempts=2)
    client.complete([{"role": "user", "content": "hi"}])
    assert "response_format" in transport.payloads[0]
    assert "response_format" not in transport.payloads[1]
    assert transport.payloads[1]["temperature"] == 0


def test_local_endpoint_headers_and_retry_after():
    spec = ModelSpec(name="qwen2.5-coder", kind="local")
    assert chat_completions_url(spec) == "http://localhost:11434/v1/chat/completions"
    assert parse_retry_after({"Retry-After": "2"}) == 2.0
    assert parse_retry_after({"Retry-After": "soon"}) is None
    priced = resolve_model_spec("gpt-4o-mini")
    assert priced.input_usd_per_million == 0.15
    assert priced.output_usd_per_million == 0.60
    unknown = resolve_model_spec("some-local-model", kind="local", input_cost=0, output_cost=0)
    assert unknown.input_usd_per_million == 0
    assert unknown.api_base == "http://localhost:11434/v1"


def test_authorization_header_follows_the_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    spec = ModelSpec(name="gpt-4o-mini")
    assert "Authorization" not in request_headers(spec)
    monkeypatch.setenv("OPENAI_API_KEY", "test-token")
    assert request_headers(spec)["Authorization"] == "Bearer test-token"


def test_anthropic_provider_explains_a_missing_litellm():
    spec = ModelSpec(name="anthropic/claude", kind="frontier", provider="anthropic")
    client = LLMClient(spec, transport=FakeTransport([]))
    try:
        import litellm  # noqa: F401
    except ImportError:
        with pytest.raises(LLMClientError, match="litellm"):
            client.complete([{"role": "user", "content": "hi"}])
    else:
        pytest.skip("litellm is installed; this assertion is about the missing-package path")


def test_newer_openai_models_get_max_completion_tokens_and_their_default_temperature():
    transport = FakeTransport([
        LLMClientError("Unsupported parameter: 'max_tokens' ... Use 'max_completion_tokens' instead.", status=400),
        LLMClientError("Unsupported value: 'temperature' does not support 0 with this model.", status=400),
        _body(), _body()])
    client = LLMClient(ModelSpec(name="gpt-test", max_output_tokens=9), transport=transport, max_attempts=2)
    client.complete([{"role": "user", "content": "hi"}])
    client.complete([{"role": "user", "content": "again"}])           # learned once, no new rejections
    assert transport.payloads[0]["max_tokens"] == 9 and transport.payloads[0]["temperature"] == 0
    assert "max_tokens" not in transport.payloads[1] and transport.payloads[1]["max_completion_tokens"] == 9
    assert "temperature" not in transport.payloads[2] and len(transport.payloads) == 4
    # A request sent before a parallel one learned the new name is still retried.
    class Racing(FakeTransport):
        def post(self, payload, spec):
            if not self.payloads:
                racing.token_param = "max_completion_tokens"       # the parallel request got there first
            return super().post(payload, spec)

    late = Racing([LLMClientError("Use 'max_completion_tokens' instead.", status=400), _body()])
    racing = LLMClient(ModelSpec(name="gpt-test"), transport=late, max_attempts=2)
    racing.complete([{"role": "user", "content": "hi"}])
    assert "max_tokens" in late.payloads[0] and "max_completion_tokens" in late.payloads[1]
    with pytest.raises(LLMClientError):
        LLMClient(ModelSpec(name="gpt-test"), transport=FakeTransport([LLMClientError("bad model", status=400)]),
                  max_attempts=2).complete([{"role": "user", "content": "hi"}])
