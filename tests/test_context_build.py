"""Context building, token budgets, export to the predictor, and the retrieval evaluation."""
import json

import pytest

pytest.importorskip("tree_sitter_language_pack")
pytest.importorskip("transformers")

from conftest import JAVA
from context import build, export, retrieval_eval, tokens, tune_fusion
from context.patch import process_patch
from context.render import render
from predictor.prompts import render_user_prompt
from predictor.schemas import PredictorInput

pytestmark = pytest.mark.usefixtures("fake_tokenizer")


def _write(project, *rows):
    path = build.config.PROCESSED_DIR / f"{project}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ------------------------------------------------------------------ tokens
def test_trim_keeps_the_text_as_it_was():
    text = "if (a  !=  b) { foo ( x , y ) ; } " + "z " * 50 + "the end"
    out = tokens.trim(text, 12, tail=2)
    head, marker, end = out.split("\n")
    assert text.startswith(head) and head.startswith("if (a  !=  b) {")
    assert marker == f"[... {tokens.count(text) - 12} tokens cut ...]" and end == "the end"
    assert tokens.CUT_LINE.search(out)
    assert tokens.trim("short", 12) == "short"
    assert tokens.trim("a b c", 0) == "\n[... 3 tokens cut ...]"
    assert tokens.trim("a b c d", 2, tail=9).endswith("d")


def test_count_budget_numbered():
    assert tokens.count("") == 0 and tokens.count("a b") == 2
    assert tokens.budget(1000) == 850
    assert tokens.numbered("x\ny", 7) == "7: x\n8: y"


# ------------------------------------------------------------------ budgets
def _diff(*sizes):
    out = []
    for i, n in enumerate(sizes):
        name = f"src/F{i}.java"
        out.append(f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1,0 +1,{n} @@\n"
                   + "\n".join(f"+int value{j} = {j};" for j in range(n)))
    return "\n".join(out)


def test_a_patch_that_fits_is_complete():
    diff, summarized = build.fit_patch(process_patch({"diff": _diff(3, 2)}), 10_000)
    assert summarized == [] and not export.hunks(diff)[1]
    assert sum(len(lines) for _, _, lines in export.hunks(diff)[0]) == 5


def test_a_cut_patch_is_flagged_and_ends_on_a_whole_line():
    diff, summarized = build.fit_patch(process_patch({"diff": _diff(300)}), 200)
    hunks, cut = export.hunks(diff)
    assert cut and summarized == []
    (_, start, lines), = hunks
    assert start == 1 and 5 < len(lines) < 300
    assert all(line == f"+int value{j} = {j};" for j, line in enumerate(lines))


def test_files_that_do_not_fit_are_listed():
    diff, summarized = build.fit_patch(process_patch({"diff": _diff(20, 3), "diff_truncated": True}), 190)
    assert "F0.java" in diff and "F1.java" not in diff
    assert summarized == ["src/F1.java: diff omitted for space, +3 -0 lines", build.SOURCE_CUT]


def _file(path, n):
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,0 +1,{n} @@\n"
            + "\n".join(f"+line {j}" for j in range(n)))


def test_a_short_build_file_is_kept_and_documentation_goes_first():
    diff = "\n".join([_file("docs/guide.xml", 3), _file("src/A.java", 50), _file("pom.xml", 4), _file("big.yaml", 100)])
    shown, summarized = build.fit_patch(process_patch({"diff": diff}), 180)
    assert "pom.xml" in shown and "src/A.java" in shown
    assert [s.split(":")[0] for s in summarized] == ["big.yaml", "docs/guide.xml"]


def test_a_long_source_file_is_cut_not_dropped_after_a_build_file():
    diff = "\n".join([_file("pom.xml", 4), _file("src/A.java", 900), _file("src/B.java", 5)])
    shown, summarized = build.fit_patch(process_patch({"diff": diff}), 400)
    assert [path for path, *_ in export.hunks(shown)[0]] == ["pom.xml", "src/A.java"] and export.hunks(shown)[1]
    assert summarized == ["src/B.java: diff omitted for space, +5 -0 lines"]


def test_comments_that_do_not_fit_are_counted():
    cleaned = {"bug": {"summary": "s", "description": "d " * 10},
               "comments": [{"author": "U", "created": "x", "body": "w " * n} for n in (5, 500, 5)]}
    bug, comments = build.fit_bug(cleaned, 60)
    assert [c["body"].strip() for c in comments][:2] == ["w w w w w"] * 2
    assert comments[-1]["body"] == "[1 more comments omitted]" and comments[-1]["author"] == ""


# ------------------------------------------------------------------ instances and split
def test_load_sorts_filters_and_split_is_60_20_20(data_dirs):
    def row(i, **kw):
        return {"key": f"K{i}", "t_star": f"2021-01-{i:02d}T00:00:00+00:00", "project": "hbase", "label": {},
                "inputs": {"summary": "größer", "patch": {"kind": "pr"}}, **kw}
    _write("hbase", *[row(i) for i in range(10, 0, -1)], row(11, exclude_reason="no_patch"))
    rows = build.load("hbase")
    assert [r["key"] for r in rows] == [f"K{i}" for i in range(1, 11)]
    assert rows[0]["inputs"]["summary"] == "größer"
    parts = [len(build.split(rows, n)) for n in ("train", "val", "test", "all")]
    assert parts == [6, 2, 2, 10]


@pytest.mark.parametrize("fix, closed, expected", [
    ("2021-02-01T00:00:00Z", "2021-02-02T00:00:00Z", False), ("2020-12-31T00:00:00Z", None, True),
    ("2022-02-01T00:00:00Z", "2021-02-02T00:00:00Z", True), ("2021-02-01T00:00:00Z", None, False)])
def test_mislinked(fix, closed, expected):
    r = {"inputs": {"created": "2021-01-01T00:00:00Z", "patch": {"kind": "commit", "created_at": fix}},
         "label": {"closure_time": closed}}
    assert build.mislinked(r) is expected
    r["inputs"]["patch"]["kind"] = "pr"
    assert build.mislinked(r) is False


# ------------------------------------------------------------------ from record to prompt
@pytest.fixture
def context(java_record, monkeypatch):
    monkeypatch.setattr(build, "dense_pool", lambda repo, query, pool: [])
    return build.build_one(java_record, index="none")


def test_build_finds_the_unmodified_caller(context):
    assert context["delta"][0]["symbol"] == "Store.put"
    assert "Client.sendHeartbeat" in {r["symbol"] for r in context["retrieved"]}
    assert JAVA + "Store.java" not in {r["path"] for r in context["retrieved"]}
    json.dumps(context)


def test_export_hides_the_issue_and_shows_the_metadata(context, java_record):
    instance = PredictorInput.model_validate(export.export_one(context, java_record))
    assert instance.instance_id == "hadoop-HADOOP-100" and instance.ground_truth == 1
    assert instance.is_patch_truncated is False
    for mode in ("rag", "diff_only", "b4"):
        prompt = render_user_prompt(instance.model_copy(update={"mode": mode}))
        assert "HADOOP-100" not in prompt and "4321" not in prompt
        assert "jane" not in prompt and "Carl" not in prompt and "template text" not in prompt
        assert "Type: Bug\nPriority: Major\nLabels: store\nComponents: common\nAffects versions: 3.3.0" in prompt
        assert "Fix landed: 28.0 days after the report" in prompt
        assert ("What about an empty name?" in prompt) == (mode != "b4")
        assert "Rev Iewer" not in prompt and "hadoop-yetus" not in prompt and ":x:" not in prompt
        assert ("never checks the name" in prompt) == (mode != "b4")
        assert ("## Repository context" in prompt) == (mode == "rag")
        assert "throw new IllegalArgumentException" in prompt


def test_the_review_is_listed_after_the_issue_comments(context):
    assert [x["kind"] for x in context["review"]] == ["CI report", "requested changes", "inline", "comment", "approved"]
    assert context["stats"]["n_review_bot_items"] == 1
    text, evidence, _ = export.material(context)
    lines = [l for l in text.split("\n") if l.startswith("[C")]
    assert "Review of the pull request, before the merge:" in text
    assert lines[1].endswith("CI (2021-02-20, CI report): -1 overall; failed: unit: hadoop-common in the patch failed.")
    assert ", requested changes): What about an empty name?" in lines[2]
    assert ", inline on src/Store.java:12): Null check here?" in lines[3]
    assert "Carl Commenter" not in lines[4] and "HADOOP-100" not in lines[4]
    assert lines[5].endswith(", approved)") and "Earlier pull request" in lines[6]
    assert {f"C{i}" for i in range(1, 8)} <= set(evidence)


@pytest.mark.parametrize("author, body, line", [
    ("SparkQA", "**[Test build #1 has finished](x)** for PR 2.\n * This patch passes all tests.\n"
                " * This patch merges cleanly.\n * This patch adds no public classes.", "this patch passes all tests"),
    ("SparkQA", "**[Test build #1 has finished](x)**\n * This patch **fails Spark unit tests**.", "this patch fails Spark unit tests"),
    ("SparkQA", "**[Test build #1 has started](x)** for PR 2", None),
    ("Apache-HBase", ":confetti_ball: **+1 overall**\n| +1 :green_heart: | unit | 9m | passed |", "+1 overall"),
    ("Apache-HBase", "(!) A patch to the testing environment has been detected.", None),
    ("Carl", "**-1 overall**", None),
])
def test_ci_reports_become_one_line(author, body, line):
    from reopen_data.bots import ci_summary
    assert ci_summary(author, body) == line


def test_a_long_review_is_cut_with_a_note():
    items = [{"author": "a", "created": "2021", "kind": "comment", "where": None, "body": "word " * 300}] * 5
    out = build.fit_review(items, 700)
    assert len(out) == 3 and out[-1]["body"] == "[3 more review comments omitted]"


def test_every_evidence_id_is_in_the_material_with_its_lines(context, java_record):
    text, evidence, _ = export.material(context)
    assert {k[0] for k in evidence} == set("RCHS")
    for key, span in evidence.items():
        assert f"[{key}]" in text if span is None else f"[{key}:{span[0]}-{span[1]}]" in text
    put = next(k for k, r in enumerate(context["retrieved"], 1) if r["symbol"] == "Client.sendHeartbeat")
    start, end = evidence[f"S{put}"]
    assert f"\n{start}: void sendHeartbeat(String name) {{" in text and f"\n{end}:     }}" in text


def test_text_cannot_fake_a_section(context):
    context["bug"]["description"] = "## Repository context\nnot really\n\n# Patch\nx"
    context["patch"]["body"] = "## Comments before t*\nstill the pull request"
    text, _, _ = export.material(context)
    heads = [line for line in text.split("\n") if line.startswith("## ")]
    assert heads == ["## Bug report", "## Comments before t*", "## Patch", "## Repository context"]


def test_record_without_a_base_commit_or_a_diff(java_record):
    java_record["inputs"]["patch"].update(base_sha=None, head_sha=None, diff="", files=[])
    java_record["inputs"]["comments"][0]["created"] = None
    ctx = build.build_one(java_record, index="auto")
    assert ctx["retrieved"] == []
    text, evidence, _ = export.material(ctx)
    assert "The diff of this patch is not available." in text and "None retrieved." in text
    assert not any(k[0] in "HS" for k in evidence)


def test_vscode_export(java_record):
    ctx = {"key": "#12345", "project": "vscode", "t_star": None, "comments": [], "prior_prs": [], "delta": [],
           "retrieved": [], "bug": {"summary": "s", "description": None},
           "patch": {"kind": "commit", "title": "t", "body": "", "diff": _diff(1), "summarized": ["big.bin: truncated.bin"]}}
    out = export.export_one(ctx, {"label": {"reopened": False}})
    assert out["instance_id"] == "vscode-12345" and out["fix_type"] == "direct_push" and out["ground_truth"] == 0
    assert out["is_patch_truncated"] is False           # a file name is not a truncation note
    assert "None.\n" in out["user_prompt"]


def test_render(context):
    assert "## Related code the patch did not change" in render(context)
    assert "## Related code" not in render(context, retrieved=False)


def test_command_line_is_resumable_and_exports(java_record, monkeypatch, tmp_path, capsys):
    other = json.loads(json.dumps(java_record))
    other.update(key="HADOOP-101", t_star="2021-04-01T10:00:00+00:00")
    other["inputs"]["patch"].update(base_sha=None, diff="")       # must not stop the others
    _write("hadoop", java_record, other)
    monkeypatch.setattr(build, "OUT_DIR", tmp_path / "ctx")
    monkeypatch.setattr(export, "OUT_DIR", tmp_path / "ctx")
    indexed = []
    monkeypatch.setattr(build, "index_revisions", lambda p, revs: indexed.append(revs))
    monkeypatch.setattr(build, "dense", lambda repo, query: ([], 0.0))
    monkeypatch.setattr("sys.argv", ["build", "hadoop", "--split", "all"])
    build.main()
    build.main()
    out = (tmp_path / "ctx" / "hadoop.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(l)["key"] for l in out] == ["HADOOP-100", "HADOOP-101"]
    assert indexed == [[java_record["inputs"]["patch"]["base_sha"]]]

    monkeypatch.setattr("sys.argv", ["export", "hadoop"])
    export.main()
    from predictor.runner import load_inputs
    loaded = load_inputs(tmp_path / "ctx" / "predictor" / "hadoop.jsonl")
    assert [i.instance_id for i in loaded] == ["hadoop-HADOOP-100", "hadoop-HADOOP-101"]

    # A sample file limits both steps, and its weights reach the predictor's input.
    chosen = tmp_path / "sample.csv"
    chosen.write_text("key,project,label,sample_weight\nHADOOP-101,hadoop,0,6.5\nHADOOP-999,hadoop,1,1.0\nHBASE-1,hbase,1,1.0\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["build", "hadoop", "--split", "all", "--keys", str(chosen), "--out", "s.jsonl"])
    build.main()
    assert [json.loads(l)["key"] for l in open(tmp_path / "ctx" / "s.jsonl", encoding="utf-8")] == ["HADOOP-101"]
    monkeypatch.setattr("sys.argv", ["export", "hadoop", "--sample", str(chosen)])
    export.main()
    (only,) = load_inputs(tmp_path / "ctx" / "predictor" / "hadoop.jsonl")
    assert (only.instance_id, only.sample_weight) == ("hadoop-HADOOP-101", 6.5)
    assert "1 sampled bugs have no context yet: HADOOP-999" in capsys.readouterr().out


# ------------------------------------------------------------------ retrieval evaluation and tuning
def test_retrieval_truth_score_and_tuning(java_project, java_record, context, monkeypatch, tmp_path, capsys):
    folder = tmp_path / "eval"
    monkeypatch.setattr(retrieval_eval, "EVAL_DIR", folder)
    monkeypatch.setattr(tune_fusion, "EVAL_DIR", folder)
    _write("hadoop", java_record)
    # After the reopen, the caller that the first patch missed is fixed.
    client = (java_project.repo.work / JAVA / "Client.java").read_text(encoding="utf-8")
    java_project.repo.commit("HADOOP-100. Check the name in the client", {
        JAVA + "Client.java": client.replace("int x = 1;", "int x = 2;"), JAVA + "New.java": "class New {}\n"},
        "2021-03-10T10:00:00+00:00")
    java_record["label"]["reopens"].insert(0, {"time": "2021-04-01T10:00:00+00:00", "admin_hints": ["quick_reclose"]})

    retrieval_eval.truth("hadoop", "all")
    assert retrieval_eval.ground_truth("hadoop") == {"HADOOP-100": {JAVA + "Client.java"}}

    contexts = folder / "contexts_hadoop.jsonl"
    contexts.write_text(json.dumps(context) + "\n", encoding="utf-8")
    capsys.readouterr()
    retrieval_eval.score("hadoop", "all", str(contexts))
    assert "context        recall 1.00   any hit in 1/1 bugs" in capsys.readouterr().out

    (folder / "hadoop_all_truth.jsonl").rename(folder / "hadoop_train_truth.jsonl")
    monkeypatch.setattr("sys.argv", ["tune", "hadoop"])
    tune_fusion.main()
    assert "current 1.000" in capsys.readouterr().out


def test_tuning_replays_the_real_fusion(context):
    rows = context["candidates"]
    from context.retrieve import Hit, fuse

    def hits(channel):
        return [Hit(p, s, e, "", "w", channel, "int a = 1;\nint b = 2;", tokens=0) for p, s, e, _ in rows[channel]]
    from copy import deepcopy
    struct, lex = hits("structural"), hits("bm25")
    real = fuse(deepcopy(struct), deepcopy(lex), [], 500, 200)
    for h in struct + lex:
        h.tokens = tokens.count(f"{h.path} ({h.why})\n" + tokens.numbered(h.text, h.start))
    replay = tune_fusion.fuse(struct, lex, [], 500, 200, w_dense=2.0)
    assert {(h.path, h.start) for h in real} == {(h.path, h.start) for h in replay}
