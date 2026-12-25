from pathlib import Path

from predictor.prompts import (
    disagreement_prompt,
    evidence_for_mode,
    render_user_prompt,
    retry_user_prompt,
    strip_discussion,
    strip_repository_context,
    system_prompt,
)
from predictor.runner import load_inputs
from predictor.schemas import LLMVerdict, ValidatedResult, verdict_example

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _fixtures():
    return {item.instance_id: item for item in load_inputs(FIXTURES)}


def test_system_prompt_names_the_project_and_the_rules():
    text = system_prompt("spark", "Scala")
    assert "Apache Spark" in text
    assert "Scala" in text
    assert "Use ONLY the provided material" in text
    assert "missing_tests" in text
    assert "unclear" in text
    assert "No probabilities" in text


def test_diff_only_drops_repository_context_and_changes_step_3():
    spark = _fixtures()["spark-caller-breakage"]
    rag = render_user_prompt(spark)
    diff = render_user_prompt(spark.model_copy(update={"mode": "diff_only"}))
    assert "## Repository context" in rag
    assert "CollectLimitExec" in rag
    assert "Using the repository context" in rag
    assert "## Repository context" not in diff
    assert "CollectLimitExec" not in diff
    assert "LocalRelation" in diff
    assert "This run has no repository context" in diff
    for step in ("Step 1. Conditions", "Step 2. Patch check", "Step 4. The patch's own lines", "Step 7. Label"):
        assert step in rag and step in diff


def test_b4_keeps_the_report_and_the_patch_only():
    hbase = _fixtures()["hbase-incomplete-fix"]
    rag = render_user_prompt(hbase)
    b4 = render_user_prompt(hbase.model_copy(update={"mode": "b4"}))
    assert "Please fix the race, not only the NPE." in rag
    assert "UNIQUE_INCOMPLETE_CALLER" in rag
    assert "Please fix the race, not only the NPE." not in b4
    assert "## Comments before t*" not in b4
    assert "UNIQUE_INCOMPLETE_CALLER" not in b4
    assert "## Repository context" not in b4
    assert "[R1]" in b4 and "[R2]" in b4
    assert "IOException" in b4
    assert "This run has no issue discussion" in b4
    assert "This run has no repository context" in b4
    assert "Do not cite a [C#] id" in b4
    assert "From the bug report and the comments posted before t*" in rag
    kept = evidence_for_mode(hbase.model_copy(update={"mode": "b4"}))
    assert set(kept) == {"R1", "R2", "H1"}
    assert set(evidence_for_mode(hbase)) == {"R1", "R2", "C1", "H1", "S1"}


def test_discussion_section_with_the_paper_heading_is_removed():
    text = (
        "## Bug report\n[R1] the crash\n\n"
        "## Issue discussion before the fix was submitted\n"
        "[C1] reporter: the empty-window case is the one that fails.\n\n"
        "## Patch\n[H1] guard undefined only\n\n"
        "## Repository context (NOT modified by this patch)\n[S1] hidden caller\n"
    )
    stripped = strip_discussion(strip_repository_context(text))
    assert "empty-window case" not in stripped
    assert "hidden caller" not in stripped
    assert "[R1]" in stripped
    assert "[H1]" in stripped


def test_repository_section_in_the_middle_is_removed():
    text = (
        "## Bug report\n[R1] x\n\n"
        "## Repository context (retrieved callers)\nsecret caller\n\n"
        "## Patch\n[H1] y\n"
    )
    stripped = strip_repository_context(text)
    assert "secret caller" not in stripped
    assert "## Repository context" not in stripped
    assert "## Patch" in stripped
    assert "[R1]" in stripped
    assert "[H1]" in stripped


def test_truncation_note_follows_the_flag():
    loaded = _fixtures()
    assert "The patch text is truncated" in render_user_prompt(loaded["hbase-incomplete-fix"])
    assert "The patch text is truncated" not in render_user_prompt(loaded["spark-caller-breakage"])


def test_retry_appends_the_exact_error_and_disagreement_names_both_labels():
    original = "Please return JSON."
    error = "1 validation error for LLMVerdict\nprediction\n  Field required"
    retried = retry_user_prompt(original, error)
    assert retried.startswith(original)
    assert error in retried
    assert "Validation error:" in retried

    verdict = LLMVerdict.model_validate(verdict_example())
    validated = ValidatedResult(
        rule_label="reopen",
        n_citations=0,
        n_hallucinated=0,
        gap_ids=["c1"],
        break_ids=[],
        unverified=[],
        citations=[],
    )
    text = disagreement_prompt(verdict, validated)
    assert 'Your prediction was "no_reopen"' in text
    assert 'returns "reopen"' in text
    assert "c1" in text
