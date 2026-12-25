"""Scripted model clients and small builders shared by the unit tests."""
from __future__ import annotations

import json

from predictor.llm_client import LLMResponse
from predictor.schemas import InstanceResult, LLMVerdict, PredictorInput, verdict_example


class ScriptedClient:
    """Returns canned response strings, one per ``complete`` call."""

    def __init__(self, responses: list[str], model: str = "scripted"):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.model = model

    def complete(self, messages, *, instance_id: str | None = None) -> LLMResponse:
        self.calls.append({"messages": messages, "instance_id": instance_id})
        if not self._responses:
            raise AssertionError(f"no scripted response left for {instance_id}")
        return LLMResponse(
            content=self._responses.pop(0),
            prompt_tokens=10,
            completion_tokens=20,
            latency_s=0.0,
            model=self.model,
        )


class MappingClient:
    """One canned verdict per instance id. Raises if an id was not expected."""

    def __init__(self, by_id: dict[str, str]):
        self.by_id = by_id
        self.seen: list[str | None] = []

    def complete(self, messages, *, instance_id: str | None = None) -> LLMResponse:
        self.seen.append(instance_id)
        if instance_id not in self.by_id:
            raise AssertionError(f"unexpected instance {instance_id}")
        return LLMResponse(
            content=self.by_id[instance_id],
            prompt_tokens=10,
            completion_tokens=20,
            latency_s=0.0,
            model="scripted",
        )


def verdict_json(**overrides) -> str:
    data = verdict_example()
    data.update(overrides)
    return json.dumps(data)


def verdict(**overrides) -> LLMVerdict:
    data = verdict_example()
    data.update(overrides)
    return LLMVerdict.model_validate(data)


def condition(**overrides) -> dict:
    base = {
        "id": "c1",
        "condition": "The reported failure must be handled.",
        "source": ["R1"],
        "addressed": "no",
        "hunks": [],
        "unhandled_part": "",
    }
    base.update(overrides)
    return base


def impact(**overrides) -> dict:
    base = {
        "snippet": "S1",
        "changed_by": "H1",
        "assumption": "The caller assumes the old behavior.",
        "problem": "The new exception escapes the caller.",
        "covered_by_test": None,
    }
    base.update(overrides)
    return base


def make_input(**overrides) -> PredictorInput:
    base = {
        "instance_id": "inst-1",
        "project": "hbase",
        "language": "Java",
        "mode": "rag",
        "fix_type": "pr",
        "ground_truth": 1,
        "sample_weight": 1.0,
        "is_patch_truncated": False,
        "user_prompt": (
            "## Bug report\n[R1] The write path throws on an empty buffer.\n\n"
            "## Patch\n[H1] Guard the empty buffer.\n\n"
            "## Repository context\n[S1] UNIQUE_CALLER does not catch the new exception.\n"
        ),
        "valid_evidence": {"R1": None, "H1": None, "S1": None},
    }
    base.update(overrides)
    return PredictorInput.model_validate(base)


def make_result(**overrides) -> InstanceResult:
    base = {
        "instance_id": "r",
        "project": "hbase",
        "mode": "rag",
        "fix_type": "pr",
        "ground_truth": 0,
        "sample_weight": 1.0,
        "is_patch_truncated": False,
        "final_label": "no_reopen",
        "rule_label": "no_reopen",
        "evidence_status": "sufficient",
    }
    base.update(overrides)
    return InstanceResult.model_validate(base)
