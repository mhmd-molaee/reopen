"""Cases that went wrong before: hidden evidence, odd line separators, dropped connections."""
import pytest
import requests

from evaluation.metrics import evaluate, load_results
from predictor.__main__ import main
from predictor.llm_client import (LLMClient, LLMClientError, RequestsTransport, TransientAPIError, chat_completions_url,
                                  resolve_model_spec)
from predictor.prompts import evidence_for_mode, render_user_prompt
from predictor.runner import append_result, completed_ids, load_inputs, predict_one, run_batch
from predictor.schemas import SPARK_NEGATIVE_WEIGHT

from fakes import ScriptedClient, impact, make_input, make_result, verdict_json

MATERIAL = ("## Bug report\n[R1] crash\n\n## Comments before t*\n[C1] also on restart\n\n## Patch\n[H1] guard\n\n"
            "## Repository context\n[S1] caller\n")
EVIDENCE = {"R1": None, "C1": None, "H1": None, "S1": None}


@pytest.mark.parametrize("mode, kept", [("rag", {"R1", "C1", "H1", "S1"}), ("diff_only", {"R1", "C1", "H1"}),
                                        ("b4", {"R1", "H1"})])
def test_only_shown_evidence_can_be_cited(mode, kept):
    instance = make_input(mode=mode, user_prompt=MATERIAL, valid_evidence=EVIDENCE)
    assert set(evidence_for_mode(instance)) == kept
    prompt = render_user_prompt(instance).split("## Material")[1]
    assert {e for e in EVIDENCE if f"[{e}]" in prompt} == kept


def test_b5_cannot_reopen_on_a_snippet_it_never_saw():
    answer = verdict_json(unmodified_impacts=[impact(snippet="S1", changed_by="H1", covered_by_test=None)],
                          prediction="reopen", failure_category="caller_breakage", explanation="[S1] breaks.")
    shared = dict(user_prompt=MATERIAL, valid_evidence=EVIDENCE)
    assert predict_one(make_input(mode="rag", **shared), ScriptedClient([answer])).final_label == "reopen"
    b5 = predict_one(make_input(mode="diff_only", **shared), ScriptedClient([answer, answer]))
    assert b5.final_label == "no_reopen" and b5.n_hallucinated == 1


def test_the_prompt_does_not_name_the_issue():
    instance = make_input(instance_id="spark-SPARK-30421", user_prompt=MATERIAL, valid_evidence=EVIDENCE)
    assert "30421" not in render_user_prompt(instance)


@pytest.mark.parametrize("separator", [" ", " ", "\x85", "\x0c", "\r"])
def test_line_separators_in_an_answer_do_not_split_the_row(tmp_path, separator):
    out = tmp_path / "out.jsonl"
    answer = verdict_json(explanation=f"one{separator}two")
    run_batch([make_input(instance_id="a")], out, ScriptedClient([answer]))
    assert completed_ids(out) == {"a"}
    (row,) = load_results(out)
    assert row.verdict.explanation == f"one{separator}two"
    assert run_batch([make_input(instance_id="a")], out, ScriptedClient([])).skipped == 1

    source = tmp_path / "in.jsonl"
    source.write_text(make_input(instance_id="b", user_prompt=f"x{separator}y").model_dump_json() + "\n", encoding="utf-8")
    assert load_inputs(source)[0].user_prompt == f"x{separator}y"


def test_dropped_connections_are_retried(monkeypatch):
    class Reply:
        status_code, headers, text = 200, {}, ""

        def json(self):
            return {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

    events = [requests.ConnectionError("reset"), requests.Timeout("slow"), Reply()]

    def post(*args, **kwargs):
        event = events.pop(0)
        if isinstance(event, Exception):
            raise event
        return event

    monkeypatch.setattr(requests, "post", post)
    waits = []
    client = LLMClient(resolve_model_spec("m", kind="local"), sleep=waits.append)
    assert client.complete([{"role": "user", "content": "x"}]).prompt_tokens == 3
    assert waits == [1.0, 2.0]

    events[:] = [requests.ConnectionError("down")] * 2
    with pytest.raises(TransientAPIError, match="ConnectionError"):
        LLMClient(resolve_model_spec("m", kind="local"), sleep=waits.append, max_attempts=2).complete([])


@pytest.mark.parametrize("status, error", [(500, TransientAPIError), (401, LLMClientError)])
def test_http_errors(monkeypatch, status, error):
    class Reply:
        status_code, headers, text = status, {}, "no"

    monkeypatch.setattr(requests, "post", lambda *a, **k: Reply())
    with pytest.raises(error) as caught:
        RequestsTransport().post({}, resolve_model_spec("m"))
    assert caught.value.status == status


def test_endpoints():
    assert chat_completions_url(resolve_model_spec("m")) == "https://api.openai.com/v1/chat/completions"
    assert chat_completions_url(resolve_model_spec("m", kind="local")).startswith("http://localhost:11434/v1")


def test_spark_weight_is_the_one_the_baselines_use():
    pytest.importorskip("imblearn")
    from baseline_comparison.metrics import SPARK_NEG_WEIGHT

    assert SPARK_NEGATIVE_WEIGHT == SPARK_NEG_WEIGHT
    rows = [make_result(instance_id="n", project="spark", ground_truth=0, final_label="reopen"),
            make_result(instance_id="h", project="hbase", ground_truth=0, final_label="reopen")]
    scored = evaluate(rows, reweight_spark=True)
    assert scored.by_project["spark"].fp == SPARK_NEG_WEIGHT and scored.by_project["hbase"].fp == 1


def test_a_later_failure_does_not_replace_a_success(tmp_path):
    out = tmp_path / "r.jsonl"
    append_result(out, make_result(instance_id="a", final_label="reopen"))
    append_result(out, make_result(instance_id="a", final_label=None, error="HTTP 500"))
    (row,) = load_results(out)
    assert row.final_label == "reopen" and completed_ids(out) == {"a"}


def test_estimate_command(tmp_path, capsys):
    source = tmp_path / "in.jsonl"
    source.write_text(make_input(user_prompt=MATERIAL, valid_evidence=EVIDENCE).model_dump_json() + "\n", encoding="utf-8")
    for mode in ("rag", "diff_only", "b4"):
        assert main(["estimate", str(source), "--force-mode", mode]) == 0
    assert capsys.readouterr().out.count("Instances: 1") == 3
