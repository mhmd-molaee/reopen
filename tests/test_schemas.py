import json

import pytest
from pydantic import ValidationError

from predictor.schemas import PredictorInput, VerdictParseError, parse_verdict, verdict_example


def test_verdict_example_is_valid_and_fences_are_stripped():
    parsed = parse_verdict("```json\n" + json.dumps(verdict_example()) + "\n```")
    assert parsed.prediction == "no_reopen"
    assert parsed.recommended_fix == ""


def test_hyphenated_label_is_normalized_and_scores_are_rejected():
    data = verdict_example()
    data["prediction"] = "no-reopen"
    assert parse_verdict(json.dumps(data)).prediction == "no_reopen"
    data["score"] = 0.9
    with pytest.raises(VerdictParseError):
        parse_verdict(json.dumps(data))


def test_no_reopen_rejects_a_recommended_fix():
    data = verdict_example()
    data["recommended_fix"] = "change the caller"
    with pytest.raises(VerdictParseError):
        parse_verdict(json.dumps(data))


def test_insufficient_evidence_must_name_what_is_missing():
    data = verdict_example()
    data["evidence_status"] = "insufficient"
    data["missing_evidence"] = "  "
    with pytest.raises(VerdictParseError):
        parse_verdict(json.dumps(data))


def test_evidence_ids_and_spans_are_normalized():
    instance = PredictorInput.model_validate(
        {
            "instance_id": "x",
            "project": "Spark",
            "language": "Scala",
            "mode": "rag",
            "fix_type": "pr",
            "ground_truth": 0,
            "user_prompt": "material",
            "valid_evidence": {"r1": None, "H1": [10, 20]},
        }
    )
    assert instance.project == "spark"
    assert instance.valid_evidence == {"R1": None, "H1": (10, 20)}


def test_inverted_line_span_is_rejected():
    with pytest.raises(ValidationError):
        PredictorInput.model_validate(
            {
                "instance_id": "x",
                "project": "spark",
                "language": "Scala",
                "mode": "rag",
                "fix_type": "pr",
                "user_prompt": "material",
                "valid_evidence": {"H1": [20, 10]},
            }
        )
