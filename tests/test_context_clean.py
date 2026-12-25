"""Stage 1a: markup, stack traces, names, issue ids and bots."""
from context.clean import IdMasker, Masker, clean_bug, clean_patch_text, clean_text, jira_to_md, trim_blocks, trim_traces


def _clean(text, project="hadoop", key="HADOOP-100", mask=None, frames=None, pr=4321):
    return clean_text(text, project, mask or Masker(), frames if frames is not None else [], IdMasker(project, key, pr))


def test_jira_markup_becomes_markdown():
    out = jira_to_md("h1. Title\n{code:java}\nint x;\n{code}\n{noformat}log{noformat}\n{{name}} "
                     "[site|http://a.b] {color:red}red{color}\n{quote}one\ntwo{quote}")
    assert "# Title" in out
    assert "```java\nint x;\n```" in out
    assert "```\nlog\n```" in out
    assert "`name`" in out and "[site](http://a.b)" in out
    assert "{color" not in out and "red" in out
    assert "> one\n> two" in out


def test_library_frames_are_dropped_and_own_frames_keep_trace_order():
    trace = ("java.io.IOException: x\n\tat java.net.Socket.read(Socket.java:1)\n\tat java.net.Socket.poll(Socket.java:2)\n"
             "\tat org.apache.hadoop.z.Zed.run(Zed.java:3)\n\tat org.apache.hadoop.a.Abe.go(Abe.java:4)\nCaused by: y")
    frames = []
    out = trim_traces(trace, "hadoop", frames)
    assert "Socket.read" in out                     # first frame of the trace
    assert "Socket.poll" not in out and "1 library frames omitted" in out
    assert frames == [("org.apache.hadoop.z.Zed", "run"), ("org.apache.hadoop.a.Abe", "go")]
    assert out.endswith("Caused by: y")


def test_long_blocks_keep_head_and_tail():
    body = "\n".join(f"line{i}" for i in range(100))
    out = trim_blocks(f"```\n{body}\n```")
    assert "line0\n" in out and "line99\n" in out and "line50" not in out
    assert "65 lines omitted" in out
    short = "```\na\nb\n```"
    assert trim_blocks(short) == short


def test_dotted_jira_user_names_do_not_leak():
    out = _clean("ping [~gabor.g.somogyi] and [~accountid:5d:ab-1]")
    assert "somogyi" not in out and "5d:ab" not in out
    assert out == "ping USER1 and USER2"


def test_a_mentioned_name_that_is_a_word_leaves_the_word_alone():
    out = _clean("[~stack] please read the stack trace, thanks @Stack")
    assert out == "USER1 please read the stack trace, thanks USER1"


def test_names_from_tracker_fields_are_masked_as_words_only():
    mask = Masker()
    mask("Ann Lee")
    assert mask.text("ann lee and Ann Leeds") == "USER1 and Ann Leeds"
    assert mask("ANN LEE") == "USER1"
    assert mask(None) == "USER?"


def test_emails_are_masked_but_annotations_and_code_stay():
    out = _clean("@Override is missing, mail bob@corp.example\n{code}\n@Inject a; x@y.com\n{code}")
    assert "@Override" in out and "bob@" not in out
    assert "@Inject a; x@y.com" in out


def test_issue_ids_are_masked_and_versions_are_not():
    out = _clean("HADOOP-100 duplicates HDFS-7, not HADOOP-1001. Again hdfs: HDFS-7. "
                 "Uses spark-3.4.1, hadoop-2, UTF-8, JDK-8, SHA-256, HBASE-2.4.1")
    assert out == ("ISSUE-X duplicates ISSUE-1, not ISSUE-2. Again hdfs: ISSUE-1. "
                   "Uses spark-3.4.1, hadoop-2, UTF-8, JDK-8, SHA-256, HBASE-2.4.1")


def test_own_key_is_masked_in_any_case_and_in_urls():
    out = _clean("https://issues.apache.org/jira/browse/HADOOP-100 branch hadoop-100-fix")
    assert out == "https://issues.apache.org/jira/browse/ISSUE-X branch ISSUE-X-fix"


def test_pull_requests_and_commits():
    sha = "0123456789abcdef0123456789abcdef01234567"
    out = _clean(f"See #4321, #998 and https://github.com/apache/hadoop/pull/998/files. Broken by {sha}, "
                 f"https://github.com/apache/hadoop/commit/{sha[:10]}")
    assert out == "See PR-Y, PR-1 and PR-1. Broken by COMMIT-1, COMMIT-1"


def test_vscode_numbers_colours_and_code():
    ids = IdMasker("vscode", "#1234", 777)
    out = ids.text("#1234 like #555 and #5678, colour #333 #111111; "
                   "https://github.com/microsoft/vscode/issues/1234#issuecomment-5 fixed in #777\n```\n#5678\n```")
    assert out == "ISSUE-X like #555 and ISSUE-1, colour #333 #111111; ISSUE-X fixed in PR-Y\n```\n#5678\n```"
    other = IdMasker("vscode", "#1234").text("https://github.com/xtermjs/xterm.js/issues/1234")
    assert other == "ISSUE-1"                       # same number, other repository


def test_code_keeps_everything_but_the_own_key():
    ids = IdMasker("spark", "SPARK-30421")
    assert ids.code('test("SPARK-30421: x") // SPARK-1 #1234') == 'test("ISSUE-X: x") // SPARK-1 #1234'
    assert ids.code("[^SPARK-30421_ci.html] spark-304210 xSPARK-30421") == "[^ISSUE-X_ci.html] spark-304210 xSPARK-30421"
    vscode = IdMasker("vscode", "#1234")
    assert vscode.code("test('issue #1234: x') // #12345 #999") == "test('issue ISSUE-X: x') // #12345 #999"
    assert vscode.text("fix#1234, Microsoft/vscode#1234") == "fixISSUE-X, ISSUE-X"
    assert vscode.code("a/b#1234 &#1234; #1234ab") == "a/b#1234 &#1234; #1234ab"
    assert IdMasker("vscode", "#12").code("a #12") == "a #12"


def test_pr_template_comments_are_removed():
    ids = IdMasker("spark", "SPARK-5", 12)
    out = clean_patch_text("### What\r\n<!--\nPlease write\n-->\r\nA fix.", Masker(), ids)
    assert out == "### What\n\nA fix."
    assert clean_patch_text(None, Masker(), ids) == ""


def test_clean_bug(java_record):
    out = clean_bug(java_record)
    assert out["n_bot_comments"] == 1               # "HBase QA", from reopen_data.bots
    assert [c["author"] for c in out["comments"]] == ["USER2"]
    assert out["comments"][0]["body"].startswith("USER1 is right")
    assert out["bug"]["summary"] == "ISSUE-X: heartbeat fails with a null name"
    assert "jane" not in out["bug"]["description"] and "ISSUE-1" in out["bug"]["description"]
    assert out["frames"] == [("org.apache.hadoop.app.Client", "sendHeartbeat")]
    assert out["prior_prs"] == [{"title": "ISSUE-X first try", "state": "closed"}]


def test_spark_pr_notice_is_a_bot_comment_whoever_posts_it(java_record):
    java_record["inputs"]["comments"] = [
        {"author": "Someone", "created": "2021-02-02T10:00:00+00:00",
         "body": "User 'x' has created a pull request for this issue:\nhttps://github.com/apache/spark/pull/1"}]
    assert clean_bug(java_record)["comments"] == []
