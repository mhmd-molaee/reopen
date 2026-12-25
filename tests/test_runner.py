"""Schema retry, one disagreement follow-up, resume, and a fixture dry run."""
import asyncio
from pathlib import Path

from predictor.prompts import render_user_prompt, system_prompt
from predictor.runner import load_inputs, predict_one, repair_trailing_partial, run_batch, run_batch_async
from predictor.schemas import parse_verdict, verdict_example

from fakes import MappingClient, ScriptedClient, condition, impact, make_input, verdict_json

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _reopen_shell(**overrides) -> str:
    base = dict(
        prediction="reopen",
        recommended_fix="Handle the remaining case.",
        failure_category="incomplete_fix",
        explanation="The findings and the label are part of the scripted response, not a live model.",
    )
    base.update(overrides)
    return verdict_json(**base)


def test_b4_drops_a_gap_that_is_cited_only_from_the_discussion():
    # The comment is the only source of the gap. B4 removes that section, so
    # [C1] is not evidence and the rule does not reopen.
    gap = _reopen_shell(
        conditions=[condition(source=["C1"], addressed="no", hunks=[])],
        explanation="The comment [C1] names a case the patch does not handle.",
    )
    parse_verdict(gap)
    material = (
        "## Bug report\n[R1] write after close throws.\n\n"
        "## Comments before t*\n[C1] the race is the real bug.\n\n"
        "## Patch\n[H1] throw if closed.\n\n"
        "## Repository context\n[S1] the caller does not lock.\n"
    )
    evidence = {"R1": None, "C1": None, "H1": None, "S1": None}
    shared = dict(user_prompt=material, valid_evidence=evidence, ground_truth=1)
    rag = predict_one(make_input(mode="rag", **shared), ScriptedClient([gap]))
    # The model still says reopen. The rule, without [C1], says no_reopen, so
    # the follow-up runs once and the rule wins.
    b4_client = ScriptedClient([gap, gap])
    b4 = predict_one(make_input(mode="b4", **shared), b4_client)
    assert rag.final_label == "reopen"
    assert rag.gap_ids == ["c1"]
    assert rag.disagreement_retried is False
    sent = b4_client.calls[0]["messages"][1]["content"]
    assert "the race is the real bug" not in sent
    assert "the caller does not lock" not in sent
    assert "[R1]" in sent and "throw if closed" in sent
    assert b4.final_label == "no_reopen"
    assert b4.rule_label == "no_reopen"
    assert b4.rule_overridden
    assert b4.gap_ids == []
    assert b4.n_hallucinated >= 1


def test_force_mode_b4_is_what_the_model_sees(tmp_path):
    material = (
        "## Bug report\n[R1] the crash.\n\n"
        "## Issue discussion before the fix was submitted\n[C1] secret comment\n\n"
        "## Patch\n[H1] the change.\n"
    )
    instance = make_input(
        instance_id="force-b4",
        user_prompt=material,
        valid_evidence={"R1": None, "C1": None, "H1": None},
        ground_truth=0,
    )
    client = ScriptedClient([verdict_json()])
    stats = run_batch([instance], tmp_path / "b4.jsonl", client, force_mode="b4")
    assert stats.completed == 1
    sent = client.calls[0]["messages"][1]["content"]
    assert "Mode: b4" in sent
    assert "secret comment" not in sent
    assert "the change" in sent


def test_runner_sends_the_stage3_prompt():
    instance = make_input()
    client = ScriptedClient([verdict_json()])
    result = predict_one(instance, client)
    assert result.succeeded
    assert result.n_calls == 1
    assert client.calls[0]["messages"][0]["content"] == system_prompt(instance.project, instance.language)
    assert client.calls[0]["messages"][1]["content"] == render_user_prompt(instance)
    assert client.calls[0]["instance_id"] == instance.instance_id


def test_schema_retry_appends_the_error_once():
    good = verdict_json()
    parse_verdict(good)
    client = ScriptedClient(["NOT_JSON", good])
    result = predict_one(make_input(ground_truth=0), client)
    assert result.succeeded
    assert result.schema_retried
    assert result.final_label == "no_reopen"
    assert len(client.calls) == 2
    first = client.calls[0]["messages"][-1]["content"]
    second = client.calls[1]["messages"][-1]["content"]
    assert "Validation error:" not in first
    assert second.startswith(first.rstrip())
    assert "Validation error:" in second
    assert "Expecting value" in second
    assert len(client.calls[1]["messages"]) == 2


def test_schema_retry_stops_after_the_second_failure():
    client = ScriptedClient(["NOT_JSON", "STILL_NOT_JSON"])
    result = predict_one(make_input(), client)
    assert not result.succeeded
    assert result.schema_retried
    assert result.n_calls == 2
    assert result.final_label is None
    assert result.error


def test_disagreement_retries_once_and_then_uses_the_rule():
    # The model predicts reopen off missing_tests alone. The rule says no_reopen.
    wrong = _reopen_shell(
        missing_tests=["No test for the empty buffer."],
        failure_category="untested_edge_case",
        conditions=[],
        unmodified_impacts=[],
    )
    parse_verdict(wrong)
    client = ScriptedClient([wrong, wrong])
    instance = make_input(ground_truth=0)
    result = predict_one(instance, client)
    assert len(client.calls) == 2
    assert result.disagreement_retried
    assert result.rule_overridden
    assert result.rule_label == "no_reopen"
    assert result.final_label == "no_reopen"
    assert result.verdict is not None and result.verdict.prediction == "reopen"
    follow = client.calls[1]["messages"]
    assert len(follow) == 4
    assert follow[2]["role"] == "assistant"
    assert 'Your prediction was "reopen"' in follow[3]["content"]
    assert 'returns "no_reopen"' in follow[3]["content"]
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 40

    from evaluation.metrics import evaluate

    scored = evaluate([result])
    # ground truth is no_reopen and the override keeps the rule, so this is a true negative.
    assert scored.overall.tn == 1
    assert scored.overall.fp == 0


def test_disagreement_accepts_a_corrected_prediction():
    wrong = _reopen_shell(missing_tests=["No test."], conditions=[], unmodified_impacts=[])
    fixed = verdict_json()
    parse_verdict(wrong)
    parse_verdict(fixed)
    client = ScriptedClient([wrong, fixed])
    result = predict_one(make_input(ground_truth=0), client)
    assert len(client.calls) == 2
    assert result.disagreement_retried
    assert not result.rule_overridden
    assert result.final_label == "no_reopen"
    assert result.verdict is not None and result.verdict.prediction == "no_reopen"


def test_disagreement_revalidates_revised_findings():
    wrong = _reopen_shell(missing_tests=["No test."], conditions=[], unmodified_impacts=[])
    revised = _reopen_shell(conditions=[condition(addressed="no", source=["R1"], hunks=["H1"])])
    parse_verdict(wrong)
    parse_verdict(revised)
    client = ScriptedClient([wrong, revised])
    result = predict_one(make_input(), client)
    assert len(client.calls) == 2
    assert not result.rule_overridden
    assert result.final_label == "reopen"
    assert result.gap_ids == ["c1"]


def test_batch_resumes_and_drops_a_partial_trailing_line(tmp_path):
    first = make_input(instance_id="inst-1", ground_truth=0)
    second = make_input(instance_id="inst-2", ground_truth=1)
    out = tmp_path / "out.jsonl"
    client = ScriptedClient([verdict_json()])
    stats = run_batch([first], out, client)
    assert stats.completed == 1

    with out.open("ab") as handle:
        handle.write(b'{"instance_id": "inst-2", "final_label": "reopen", "error": null}')
    repair_trailing_partial(out)
    assert out.read_bytes().endswith(b"\n")
    assert b"inst-2" not in out.read_bytes()

    class Boom:
        def complete(self, messages, *, instance_id=None):
            raise AssertionError(f"completed instance was sent to the model: {instance_id}")

    again = MappingClient({"inst-2": _reopen_shell(conditions=[condition(source=["R1"], hunks=["H1"])])})
    parse_verdict(again.by_id["inst-2"])
    stats = run_batch([first, second], out, again)
    assert stats.skipped == 1
    assert stats.completed == 1
    assert again.seen == ["inst-2"]
    # A client that refuses every call must not be invoked for a finished id.
    stats = run_batch([first, second], out, Boom())
    assert stats.skipped == 2
    assert stats.completed == 0


def _canned(instance_id: str) -> str:
    if instance_id == "spark-caller-breakage":
        raw = _reopen_shell(
            conditions=[
                condition(
                    id="c1",
                    condition="Empty input must not surface a raw NullPointerException.",
                    source=["R1"],
                    addressed="yes",
                    hunks=["H1"],
                )
            ],
            unmodified_impacts=[impact(snippet="S1", changed_by="H1", covered_by_test=None)],
            missing_tests=["No test executes the unmodified caller on an empty relation."],
            failure_category="caller_breakage",
            recommended_fix="Catch IllegalArgumentException in CollectLimitExec.doExecute.",
            explanation=(
                "The patch replaces the null pointer with IllegalArgumentException [H1], matching the report [R1]. "
                "The unmodified caller [S1] does not catch that exception, so the task fails. "
                "No covering test asserts the caller. The bug will be reopened."
            ),
        )
    elif instance_id == "hbase-incomplete-fix":
        raw = _reopen_shell(
            conditions=[
                condition(
                    id="c1",
                    condition="write() after close must throw IOException rather than a NullPointerException.",
                    source=["R1"],
                    addressed="yes",
                    hunks=["H1"],
                ),
                condition(
                    id="c2",
                    condition="close() must not race with a concurrent write.",
                    source=["R2", "C1"],
                    addressed="no",
                    hunks=[],
                ),
            ],
            failure_category="incomplete_fix",
            recommended_fix="Hold the stream lock across close() so a concurrent write cannot observe a half-flushed buffer.",
            explanation=(
                "The patch handles write-after-close [R1] in [H1]. "
                "The race between close and write [R2] is still unhandled, and the later comment [C1] says that is the production failure. "
                "The issue will be reopened until close is serialized with write."
            ),
        )
    elif instance_id == "cassandra-covered-fix":
        raw = verdict_json(
            conditions=[
                condition(
                    id="c1",
                    condition="The counter cache must not return a stale value after a memtable flush.",
                    source=["R1"],
                    addressed="yes",
                    hunks=["H1"],
                )
            ],
            unmodified_impacts=[
                impact(
                    snippet="S1",
                    changed_by="H1",
                    assumption="A reader may observe the pre-flush counter.",
                    problem="Flush drops the cache entry.",
                    covered_by_test="H2",
                )
            ],
            failure_category="none",
            prediction="no_reopen",
            recommended_fix="",
            explanation=(
                "The flush path invalidates the cache entry [H1], which is what the report asked for [R1]. "
                "The read path [S1] now observes the post-flush value. "
                "The new test [H2] asserts that value after a flush. The submission should not be reopened."
            ),
        )
    else:
        raise AssertionError(instance_id)
    parse_verdict(raw)
    return raw


def test_end_to_end_dry_run_on_fixtures(tmp_path):
    instances = load_inputs(FIXTURES)
    assert {item.instance_id for item in instances} == {
        "spark-caller-breakage",
        "hbase-incomplete-fix",
        "cassandra-covered-fix",
    }
    client = MappingClient({item.instance_id: _canned(item.instance_id) for item in instances})
    out = tmp_path / "predictions.jsonl"
    stats = run_batch(FIXTURES, out, client)
    assert stats.completed == 3
    assert stats.failed == 0
    assert stats.overrides == 0
    assert sorted(client.seen) == sorted(item.instance_id for item in instances)

    by_id = {row.instance_id: row for row in stats.results}
    assert by_id["spark-caller-breakage"].final_label == "reopen"
    assert by_id["spark-caller-breakage"].failure_category == "caller_breakage"
    assert by_id["spark-caller-breakage"].n_hallucinated == 0
    assert by_id["hbase-incomplete-fix"].final_label == "reopen"
    assert by_id["hbase-incomplete-fix"].gap_ids == ["c2"]
    assert by_id["cassandra-covered-fix"].final_label == "no_reopen"
    assert by_id["cassandra-covered-fix"].break_ids == []

    from evaluation.metrics import evaluate
    from evaluation.report import write_report
    from evaluation.tables import ScoreRow

    scored = evaluate(stats.results)
    assert scored.overall.precision == 1.0
    assert scored.overall.recall == 1.0
    assert scored.overall.f1 == 1.0
    assert scored.overall.mcc == 1.0
    assert scored.by_fix_type["pr"].n_labeled == 2
    assert scored.by_fix_type["direct_push"].tn == 1
    assert scored.by_truncation["truncated"].n_labeled == 1

    class Boom:
        def complete(self, messages, *, instance_id=None):
            raise AssertionError(instance_id)

    second = run_batch(FIXTURES, out, Boom())
    assert second.skipped == 3
    assert second.completed == 0

    report = write_report(
        tmp_path / "eval",
        rag_path=out,
        baselines=[
            ScoreRow("B1", "spark", 0.07, 0.71, 0.13, 0.03),
            ScoreRow("B2", "hbase", 0.10, 0.40, 0.16, 0.05),
        ],
    )
    text = (report / "comparison.md").read_text(encoding="utf-8")
    latex = (report / "comparison.tex").read_text(encoding="utf-8")
    assert "RAG" in text and "B1" in text and "B2" in text
    assert r"\toprule" in latex

    async_out = tmp_path / "async.jsonl"
    async_client = MappingClient({item.instance_id: _canned(item.instance_id) for item in instances})
    async_stats = asyncio.run(run_batch_async(FIXTURES, async_out, async_client, concurrency=2))
    assert async_stats.completed == 3
    assert {row.final_label for row in async_stats.results} == {"reopen", "no_reopen"}
