"""Stage 4: hallucinated citations, the decision rule, and missing tests."""
from predictor.validator import validate_verdict

from fakes import condition, impact, verdict

EVIDENCE = {
    "R1": None,
    "R2": None,
    "C1": None,
    "H1": (10, 20),
    "H2": (30, 40),
    "S1": (40, 55),
}


def _rule(**overrides):
    return validate_verdict(verdict(**overrides), EVIDENCE)


def test_hallucinated_citation_is_stripped_from_the_decision():
    # A real gap (c2) survives. The condition that cites H99 does not.
    result = _rule(
        conditions=[
            condition(id="c1", addressed="no", source=["R1"], hunks=["H99"]),
            condition(id="c2", addressed="no", source=["[R2]"], hunks=[]),
        ],
        prediction="reopen",
        recommended_fix="Handle the second condition.",
        failure_category="incomplete_fix",
        explanation="Condition c2 is still open [R2]. Condition c1 cited a hunk that is not in the patch.",
    )
    assert result.rule_label == "reopen"
    assert result.gap_ids == ["c2"]
    assert result.n_hallucinated >= 1
    assert result.n_citations > result.n_hallucinated
    assert any("c1" in item for item in result.unverified)
    assert not any(not item.valid and item.evidence_id == "R2" for item in result.citations)


def test_out_of_range_line_span_is_hallucinated_and_in_range_span_counts():
    outside = _rule(
        conditions=[condition(addressed="no", source=["R1"], hunks=["H1:10-21"])],
        prediction="reopen",
        recommended_fix="fix",
        failure_category="incomplete_fix",
        explanation="The cited lines run past the hunk.",
    )
    assert outside.rule_label == "no_reopen"
    assert outside.gap_ids == []
    assert outside.n_hallucinated == 1
    assert any(item.reason == "out_of_range" for item in outside.citations)

    inside = _rule(
        conditions=[condition(addressed="no", source=["R1"], hunks=["[H1:10-20]"])],
        prediction="reopen",
        recommended_fix="fix",
        failure_category="incomplete_fix",
        explanation="The cited lines sit inside the hunk.",
    )
    assert inside.rule_label == "reopen"
    assert inside.gap_ids == ["c1"]
    assert inside.n_hallucinated == 0

    prose_range = _rule(
        conditions=[condition(addressed="no", source=["R1:1-2"], hunks=[])],
        prediction="reopen",
        recommended_fix="fix",
        failure_category="incomplete_fix",
        explanation="A paragraph has no line numbers.",
    )
    assert prose_range.rule_label == "no_reopen"
    assert any(item.reason == "out_of_range" for item in prose_range.citations)


def test_addressed_no_is_a_gap_and_partial_needs_both_sides():
    assert _rule(conditions=[condition(addressed="no", source=["R1"], hunks=[])]).rule_label == "reopen"

    partial = _rule(
        conditions=[
            condition(addressed="partial", unhandled_part="negative timestamps", hunks=["H1"], source=["R1"])
        ]
    )
    assert partial.gap_ids == ["c1"]

    empty_remainder = _rule(
        conditions=[condition(addressed="partial", unhandled_part="  ", hunks=["H1"], source=["R1"])]
    )
    assert empty_remainder.rule_label == "no_reopen"
    assert empty_remainder.gap_ids == []

    missing_hunk = _rule(
        conditions=[condition(addressed="partial", unhandled_part="the race", hunks=[], source=["R1"])]
    )
    assert missing_hunk.rule_label == "no_reopen"
    assert missing_hunk.unverified

    wrong_role = _rule(conditions=[condition(addressed="no", source=["H1"], hunks=[])])
    assert wrong_role.rule_label == "no_reopen"
    assert wrong_role.unverified


def test_unclear_and_yes_are_not_gaps():
    unclear = _rule(conditions=[condition(addressed="unclear", source=["R1"], hunks=[])])
    addressed = _rule(conditions=[condition(addressed="yes", source=["R1"], hunks=["H1"])])
    assert unclear.rule_label == "no_reopen"
    assert addressed.rule_label == "no_reopen"
    assert unclear.gap_ids == [] and addressed.gap_ids == []


def test_missing_tests_alone_do_not_reopen():
    alone = _rule(
        missing_tests=["No test covers the empty buffer."],
        prediction="reopen",
        recommended_fix="Add a test.",
        failure_category="untested_edge_case",
        explanation="There is no test, but no cited gap or break either.",
    )
    assert alone.rule_label == "no_reopen"
    assert alone.gap_ids == [] and alone.break_ids == []

    with_break = _rule(
        missing_tests=["No test covers the empty buffer."],
        unmodified_impacts=[impact(covered_by_test=None)],
        prediction="reopen",
        recommended_fix="Catch the exception in the caller.",
        failure_category="caller_breakage",
        explanation="The unmodified caller breaks, and there is also no test.",
    )
    assert with_break.rule_label == "reopen"
    assert with_break.break_ids


def test_break_requires_both_sides_and_a_real_covering_test_outranks_it():
    broken = _rule(unmodified_impacts=[impact(covered_by_test=None)])
    assert broken.rule_label == "reopen"
    assert broken.n_hallucinated == 0

    covered = _rule(unmodified_impacts=[impact(covered_by_test="H2")])
    assert covered.rule_label == "no_reopen"
    assert covered.break_ids == []

    fake_test = _rule(unmodified_impacts=[impact(covered_by_test="H9")])
    assert fake_test.rule_label == "reopen"
    assert fake_test.n_hallucinated == 1
    assert fake_test.break_ids

    missing_snippet = _rule(unmodified_impacts=[impact(snippet="S9", covered_by_test=None)])
    assert missing_snippet.rule_label == "no_reopen"
    assert missing_snippet.break_ids == []
    assert missing_snippet.unverified


def test_a_defect_needs_its_hunk_and_a_stated_failure():
    real = {"hunk": "H1:12-13", "defect": "The quote is never closed.", "failure": "The script stops with a syntax error."}
    result = _rule(patch_defects=[real])
    assert result.rule_label == "reopen" and result.defect_ids == ["defect[0] H1:12-13"]
    for bad, reason in (({"hunk": "H9"}, "hallucinated"), ({"hunk": "H1:12-99"}, "hallucinated"),
                        ({"hunk": "S1"}, "missing a valid H"), ({"hunk": ""}, "missing a valid H"),
                        ({"failure": ""}, "no stated failure"), ({"defect": "none"}, "no stated failure")):
        result = _rule(patch_defects=[{**real, **bad}])
        assert result.rule_label == "no_reopen" and result.defect_ids == [] and reason in result.unverified[0]


def test_explanation_citations_are_not_part_of_the_decision():
    result = _rule(explanation="An unverified worry about a caller that was never retrieved [R99].")
    assert result.n_citations == 0
    assert result.n_hallucinated == 0
    assert result.rule_label == "no_reopen"


def test_boundary_line_range_on_a_snippet_is_accepted():
    result = _rule(
        unmodified_impacts=[impact(snippet="S1:40-55", changed_by="H1", covered_by_test=None)]
    )
    assert result.n_hallucinated == 0
    assert result.rule_label == "reopen"
    past = _rule(
        unmodified_impacts=[impact(snippet="S1:40-56", changed_by="H1", covered_by_test=None)]
    )
    assert past.rule_label == "no_reopen"
    assert past.n_hallucinated == 1
