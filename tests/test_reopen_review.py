"""Fetching the fix PRs' review discussion (t* at the merge), without a network."""
import json
from types import SimpleNamespace

import requests

from reopen_data import config, review

HBASE = config.PROJECTS["hbase"]


def _who(login, bot=False):
    return {"__typename": "Bot" if bot else "User", "login": login}


def _pr(n, comments=1, reviews=1, total=None, inline_total=None):
    inline = [{"databaseId": 10 * n + k, "author": _who("rev"), "createdAt": f"2021-01-0{k + 2}T00:00:00Z",
               "body": f"nit {k}", "path": "A.java", "line": None, "originalLine": 7, "diffHunk": "@@",
               "outdated": True, "replyTo": {"databaseId": 10 * n} if k else None} for k in range(2)]
    return {"number": n, "createdAt": "2021-01-01T00:00:00Z", "mergedAt": "2021-01-05T00:00:00Z", "closedAt": None,
            "comments": {"totalCount": total or comments, "nodes": [
                {"author": _who("github-actions", bot=True), "createdAt": "2021-01-01T01:00:00Z", "body": "CI ok"}
            ] * comments},
            "reviews": {"totalCount": reviews, "nodes": [
                {"author": None, "state": "CHANGES_REQUESTED", "submittedAt": "2021-01-02T00:00:00Z", "body": "",
                 "comments": {"totalCount": inline_total or 2, "nodes": list(reversed(inline))}}] * reviews}}


def _client(answer):
    sent = []

    def graphql(q, v=None):
        sent.append(q)
        return answer(q) if callable(answer) else answer
    return SimpleNamespace(graphql=graphql, sent=sent, gql_calls=0)


def test_the_query_is_balanced():
    client = _client({})
    review._query(client, "o/r", [1, 2])
    for text in (review.FRAGMENT, client.sent[0]):
        assert text.count("{") == text.count("}") and text.count("(") == text.count(")")


def test_a_pr_is_normalised_like_the_rest_records():
    rec, complete = review._norm("apache/hbase", _pr(5))
    assert complete and rec["source"] == "graphql" and rec["merged_at"] == "2021-01-05T00:00:00Z"
    assert rec["comments"] == [{"author": "github-actions[bot]", "created_at": "2021-01-01T01:00:00Z", "body": "CI ok"}]
    assert rec["reviews"][0] == {"author": None, "state": "CHANGES_REQUESTED",
                                 "submitted_at": "2021-01-02T00:00:00Z", "body": ""}
    first, reply = rec["review_comments"]  # sorted by time
    assert (first["id"], first["line"], first["in_reply_to"], reply["in_reply_to"]) == (50, 7, None, 50)


def test_a_long_discussion_goes_to_rest_and_a_missing_pr_is_marked():
    answer = {"data": {"repository": {"n1": _pr(1), "n2": _pr(2, total=150), "n3": _pr(3, inline_total=31),
                                      "n4": None, "n5": None}},
              "errors": [{"type": "NOT_FOUND", "path": ["repository", "n4"]},
                         {"type": "SERVER", "path": ["repository", "n5"]}]}
    got, rest = review._batch(_client(answer), "apache/hbase", [1, 2, 3, 4, 5])
    assert set(got) == {1, 4} and got[4]["missing"] and rest == [2, 3]  # 5 is retried on the next run


def test_a_failing_batch_is_split_down_to_single_prs():
    def answer(q):
        if q.count("pullRequest(") > 1 or "n3:" in q:
            raise requests.HTTPError("502")
        n = int(q.split("pullRequest(number: ")[1].split(")")[0])
        return {"data": {"repository": {f"n{n}": _pr(n)}}}
    got, rest = review._batch(_client(answer), "apache/hbase", [1, 2, 3, 4])
    assert sorted(got) == [1, 2, 4] and rest == [3]


def test_run_fetches_only_what_is_missing(data_dirs, monkeypatch):
    (config.PROCESSED_DIR / "hbase_labels.csv").write_text(
        "issue_id,fix_kind,primary_pr\n11,pr,1.0\n12,commit,\n13,pr,2\n14,pr,2\n", encoding="utf-8")
    monkeypatch.setattr(review, "fetch_rest", lambda c, repo, n: {"repo": repo, "number": n, "source": "rest"})
    data = {"n1": _pr(1), "n2": _pr(2, total=101)}
    client = _client(lambda q: {"data": {"repository": {k: v for k, v in data.items() if f"{k}:" in q}}})
    stats = review.run_project(HBASE, client)
    assert (stats["to_fetch"], stats["graphql"], stats["rest"], stats["failed"]) == (2, 1, 1, 0)
    saved = json.loads((review.review_dir(HBASE) / "11.json").read_text(encoding="utf-8"))
    assert list(saved["prs"]) == ["apache/hbase#1"] and saved["prs"]["apache/hbase#1"]["comments"]
    assert review.load_review(HBASE, "14")["prs"]["apache/hbase#2"]["source"] == "rest"  # one PR, two issues
    assert review.load_review(HBASE, "12") is None
    assert review.run_project(HBASE, client)["to_fetch"] == 0 and len(client.sent) == 1
