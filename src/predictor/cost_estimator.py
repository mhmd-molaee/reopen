"""Pre-flight token and USD estimate for a Section 2 JSONL file.

The expected cost is one completion per instance. The upper bound assumes
every instance uses its schema retry and its one disagreement follow-up, which
is the most the runner will call. Prices come from ``ModelSpec``; they are
configuration, not a live quote. Token counts use tiktoken's ``cl100k_base``
when that package is installed, and otherwise 4 characters per token.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .llm_client import ModelSpec
from .prompts import disagreement_prompt, messages_for, retry_user_prompt
from .runner import load_inputs
from .schemas import LLMVerdict, Mode, ValidatedResult, verdict_example

_PLACEHOLDER_ERROR = "1 validation error for LLMVerdict\nprediction\n  Field required [type=missing]"

_encoder = None
_encoder_checked = False


@dataclass
class CostEstimate:
    model: str
    kind: str
    n_instances: int
    input_tokens: int
    output_tokens_expected: int
    input_tokens_upper: int
    output_tokens_upper: int
    calls_expected: int
    calls_upper: int
    usd_expected: float
    usd_upper: float
    input_usd_per_million: float
    output_usd_per_million: float
    tokenizer: str
    output_tokens_per_call: int
    by_project: dict[str, int] = field(default_factory=dict)

    def render(self) -> str:
        lines = [
            f"Model: {self.model} ({self.kind})",
            f"Instances: {self.n_instances}",
            f"Tokenizer: {self.tokenizer}",
            f"Calls: {self.calls_expected} expected, {self.calls_upper} upper "
            f"({self.output_tokens_per_call} output tokens budgeted per call)",
            f"Input tokens: {self.input_tokens} expected, {self.input_tokens_upper} upper",
            f"Output tokens: {self.output_tokens_expected} expected, {self.output_tokens_upper} upper",
            f"USD: {self.usd_expected:.4f} expected, {self.usd_upper:.4f} upper "
            f"(input ${self.input_usd_per_million:.4f}/M, output ${self.output_usd_per_million:.4f}/M)",
            "Prices are the values configured on the model spec, not a live price quote.",
        ]
        if self.kind == "frontier" and self.input_usd_per_million == 0 and self.output_usd_per_million == 0:
            lines.append("No USD price is configured; pass --input-cost and --output-cost to price this model.")
        if self.by_project:
            lines.append("Input tokens by project:")
            for project, tokens in sorted(self.by_project.items()):
                lines.append(f"  {project}: {tokens}")
        return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """Count tokens with tiktoken when it is installed, else ~4 characters per token."""
    encoder = _cl100k()
    if encoder is not None:
        return len(encoder.encode(text))
    return chars_per_four(text)


def chars_per_four(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def tokenizer_name() -> str:
    return "tiktoken" if _cl100k() is not None else "chars/4"


def estimate_cost(
    path: Path | str,
    spec: ModelSpec,
    *,
    output_tokens_per_call: int = 700,
    force_mode: Mode | None = None,
) -> CostEstimate:
    """Estimate a full pass over ``path`` before any model is called.

    ``force_mode`` renders each instance as that mode, matching ``run --force-mode``.
    """
    if output_tokens_per_call < 0:
        raise ValueError("output_tokens_per_call must be non-negative")
    instances = load_inputs(path)
    retry_extra = estimate_tokens(retry_user_prompt("", _PLACEHOLDER_ERROR))
    disagree_extra = estimate_tokens(_sample_disagreement())
    output_budget = output_tokens_per_call

    input_tokens = 0
    input_upper = 0
    by_project: dict[str, int] = {}
    for instance in instances:
        if force_mode is not None and instance.mode != force_mode:
            instance = instance.model_copy(update={"mode": force_mode})
        messages = messages_for(instance)
        prompt = "\n".join(message["content"] for message in messages)
        tokens = estimate_tokens(prompt)
        input_tokens += tokens
        # call 1: prompt. call 2: prompt + schema error. call 3: prompt + first
        # answer + disagreement prompt.
        input_upper += tokens + (tokens + retry_extra) + (tokens + output_budget + disagree_extra)
        by_project[instance.project] = by_project.get(instance.project, 0) + tokens

    n = len(instances)
    output_expected = n * output_budget
    output_upper = 3 * output_expected
    return CostEstimate(
        model=spec.name,
        kind=spec.kind,
        n_instances=n,
        input_tokens=input_tokens,
        output_tokens_expected=output_expected,
        input_tokens_upper=input_upper,
        output_tokens_upper=output_upper,
        calls_expected=n,
        calls_upper=3 * n,
        usd_expected=_usd(input_tokens, output_expected, spec),
        usd_upper=_usd(input_upper, output_upper, spec),
        input_usd_per_million=spec.input_usd_per_million,
        output_usd_per_million=spec.output_usd_per_million,
        tokenizer=tokenizer_name(),
        output_tokens_per_call=output_budget,
        by_project=by_project,
    )


def _usd(input_tokens: int, output_tokens: int, spec: ModelSpec) -> float:
    return (
        input_tokens / 1_000_000 * spec.input_usd_per_million
        + output_tokens / 1_000_000 * spec.output_usd_per_million
    )


def _sample_disagreement() -> str:
    verdict = LLMVerdict.model_validate(verdict_example())
    validated = ValidatedResult(
        rule_label="reopen",
        n_citations=1,
        n_hallucinated=1,
        gap_ids=["c1"],
        break_ids=[],
        unverified=["condition c2: hallucinated citation (R99)"],
        citations=[],
    )
    # The sample verdict predicts no_reopen while the rule says reopen, which
    # is the shape of a real disagreement prompt. The ids are only for length.
    return disagreement_prompt(verdict, validated)


def _cl100k():
    global _encoder, _encoder_checked
    if _encoder_checked:
        return _encoder
    _encoder_checked = True
    try:
        import tiktoken
    except ImportError:
        _encoder = None
        return None
    _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder
