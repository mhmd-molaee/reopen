from pathlib import Path

import pytest

from predictor.cost_estimator import chars_per_four, estimate_cost, estimate_tokens
from predictor.llm_client import resolve_model_spec
from predictor.prompts import messages_for
from predictor.runner import load_inputs

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_chars_per_four_token_fallback():
    assert chars_per_four("") == 0
    assert chars_per_four("abcd") == 1
    assert chars_per_four("abcde") == 2


def test_estimate_uses_the_rendered_prompt_and_the_configured_price():
    spec = resolve_model_spec("gpt-4o-mini", input_cost=0.15, output_cost=0.60)
    estimate = estimate_cost(FIXTURES, spec, output_tokens_per_call=700)
    expected_input = 0
    for instance in load_inputs(FIXTURES):
        messages = messages_for(instance)
        expected_input += estimate_tokens("\n".join(message["content"] for message in messages))
    assert estimate.n_instances == 3
    assert estimate.input_tokens == expected_input
    assert estimate.output_tokens_expected == 3 * 700
    assert estimate.calls_expected == 3
    assert estimate.calls_upper == 9
    assert estimate.input_tokens_upper > estimate.input_tokens
    assert estimate.output_tokens_upper == 3 * estimate.output_tokens_expected
    assert estimate.usd_expected == pytest.approx(
        expected_input / 1_000_000 * 0.15 + (3 * 700) / 1_000_000 * 0.60
    )
    assert estimate.usd_upper > estimate.usd_expected
    text = estimate.render()
    assert "gpt-4o-mini" in text
    assert "not a live price quote" in text
    assert set(estimate.by_project) == {"spark", "hbase", "cassandra"}
