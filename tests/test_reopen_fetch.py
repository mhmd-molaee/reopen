"""HTTP client, Jira and GitHub fetchers, and the resumable driver, without a network."""
import time
from types import SimpleNamespace

import pytest
import requests

from reopen_data import client as http
from reopen_data import config, fetch, github, jira, submission
from reopen_data.client import AuthError, HttpClient, RateLimited

HADOOP, VSCODE = config.PROJECTS["hadoop"], config.PROJECTS["vscode"]


class Reply:
    def __init__(self, status=200, body=None, headers=None, text="", links=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text, self.links = text, links or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


class Session:
    def __init__(self, *replies):
        self.replies, self.sent, self.headers = list(replies), [], {}

    def get(self, url, params=None, headers=None, timeout=None):
        self.sent.append(SimpleNamespace(url=url, params=params, headers=headers))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def post(self, url, json=None, headers=None, timeout=None):
        return self.get(url, json, headers)


@pytest.fixture
def make(monkeypatch):
    sleeps = []
    monkeypatch.setattr(http.time, "sleep", sleeps.append)
    monkeypatch.setattr(http, "_GATES", {})
    monkeypatch.setattr(config, "HOST_MIN_INTERVAL", {})
    http._JIRA_TOKEN_REJECTED.clear()

    def build(*replies, jira_token=""):
        c = HttpClient(github_token="t", jira_token=jira_token)
        c.session = Session(*replies)
        c.sleeps = sleeps
        return c
    yield build
    http._JIRA_TOKEN_REJECTED.clear()


def test_retries_and_missing(make):
    c = make(requests.ConnectionError("x"), Reply(502), Reply(200, {"a": 1}))
    assert c.get_json(f"{config.GITHUB_API}/x") == {"a": 1}
    assert len(c.sleeps) == 2
    assert make(Reply(404)).get_json(f"{config.GITHUB_API}/x", allow_missing=True) is None
    with pytest.raises(requests.HTTPError):
        make(Reply(404)).get_json(f"{config.GITHUB_API}/x")


def test_rate_limit_waits_or_stops(make):
    def limited(seconds):
        return Reply(403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(time.time() + seconds)})
    c = make(limited(50), Reply(200, {}))
    assert c.get_json(f"{config.GITHUB_API}/x") == {} and 45 < c.sleeps[-1] < 60
    with pytest.raises(RateLimited):
        make(limited(99999)).get(f"{config.GITHUB_API}/x")


def test_tokens_go_only_to_their_own_host(make):
    c = make(Reply(200, {}), Reply(200, {}), Reply(200, {}), jira_token="j")
    for url in (f"{config.GITHUB_API}/x", f"{config.JIRA_API}/x", "https://example.org/x"):
        c.get(url)
    assert [s.headers.get("Authorization") for s in c.session.sent] == ["Bearer t", "Bearer j", None]


def test_rejected_tokens(make):
    with pytest.raises(AuthError):
        make(Reply(401)).get(f"{config.GITHUB_API}/x")
    c = make(Reply(401), Reply(200, {"ok": 1}), jira_token="bad")
    assert c.get_json(f"{config.JIRA_API}/x") == {"ok": 1}
    assert "Authorization" not in c.session.sent[1].headers


def test_pagination_follows_links(make):
    c = make(Reply(200, [1, 2], links={"next": {"url": f"{config.GITHUB_API}/p2"}}), Reply(200, [3]))
    assert c.get_paginated(f"{config.GITHUB_API}/p1") == [1, 2, 3]


def test_graphql_waits_when_limited(make):
    c = make(Reply(200, {"errors": [{"type": "RATE_LIMITED"}]}), Reply(200, {"data": 1}))
    assert c.graphql("q") == {"data": 1} and c.sleeps


def test_jira_issue_pages_the_changelog(make):
    history = [{"created": f"2021-01-0{i}", "items": [{"field": "status", "fromString": "Open", "toString": "Closed"}]}
               for i in (1, 2)]
    issue = {"id": "9", "key": "HADOOP-9", "changelog": {"histories": history[:1], "total": 2},
             "fields": {"summary": "s", "comment": {"total": 1, "comments": [
                 {"author": {"displayName": "Ann"}, "created": "c", "body": "b"}]},
                 "priority": {"name": "Major"}, "components": [{"name": "fs"}], "issuelinks": [], "versions": None}}
    c = make(Reply(200, issue), Reply(200, {"values": history[1:]}), Reply(200, [{"object": {"url": "u", "title": "t"}}]))
    out = jira.fetch_issue(c, "9")
    assert len(out["changelog"]) == 2
    assert out["changelog"][0]["items"][0] == {"field": "status", "from": "Open", "to": "Closed"}
    assert out["priority"] == "Major" and out["components"] == ["fs"] and out["versions"] == []
    assert out["comments"][0]["author"] == "Ann" and out["remotelinks"] == [{"url": "u", "title": "t"}]
    assert jira.fetch_issue(make(Reply(404)), "9") is None


PR = {"title": "T", "body": None, "user": {"login": "pat"}, "state": "closed", "created_at": "2021-01-01T00:00:00Z",
      "merged_at": None, "base": {"ref": "trunk", "sha": "b"}, "head": {"ref": "x", "sha": "h"}}


def test_fetch_pr_and_its_fallback_for_a_huge_diff(make):
    out = github.fetch_pr(make(Reply(200, PR), Reply(200, text="diff --git a/x b/y\n")), "o/r", 1)
    assert out["files"] == ["y"] and out["body"] == "" and out["author"] == "pat" and not out["diff_truncated"]
    out = github.fetch_pr(make(Reply(200, PR), Reply(406), Reply(200, [{"filename": "z", "patch": "@@"}])), "o/r", 1)
    assert out["files"] == ["z"] and out["diff"] == "diff --git a/z b/z\n@@\n"
    assert github.fetch_pr(make(Reply(404)), "o/r", 1) is None


def test_fetch_commit_that_no_longer_exists(make):
    assert github.fetch_commit(make(Reply(422)), "o/r", "s") is None


def test_jira_pr_links():
    link = {"field": "RemoteIssueLink", "to": "links to GitHub Pull Request #5"}
    issue = {"changelog": [{"created": "2021-01-01", "items": [link]}],
             "remotelinks": [{"url": "https://github.com/apache/hadoop/pull/5"},
                             {"url": "https://github.com/x/y/pull/1"}, {"url": None}],
             "comments": [{"created": "2021-02-01", "body": "Issue resolved by pull request 7"},
                          {"created": "2021-02-02", "body": "see https://github.com/apache/hadoop/pull/5"}]}
    refs = fetch.jira_pr_refs(HADOOP, issue)
    assert [(r["repo"], r["number"]) for r in refs] == [("apache/hadoop", 5), ("apache/hadoop", 7), ("x/y", 1)]
    assert refs[0]["sources"] == ["remotelink", "comment"] and refs[0]["first_seen"] == "2021-01-01"
    assert refs[1]["sources"] == ["resolved_by_comment"]


def test_github_refs_skip_forks():
    sha, fork = "a" * 40, "b" * 40
    url = "https://api.github.com/repos/{}/commits/{}"
    issue = {"timeline": [
        {"event": "referenced", "created_at": "1", "commit_id": sha, "commit_url": url.format("microsoft/vscode", sha)},
        {"event": "closed", "created_at": "2", "commit_id": sha, "commit_url": url.format("microsoft/vscode", sha)},
        {"event": "referenced", "created_at": "3", "commit_id": fork, "commit_url": url.format("me/vscode", fork)},
        {"event": "cross-referenced", "created_at": "4", "source": {
            "is_pr": True, "html_url": "https://github.com/microsoft/vscode/pull/8", "merged_at": "5"}}]}
    prs, commits = fetch.github_refs(VSCODE, issue)
    assert [p["number"] for p in prs] == [8]
    assert [(c["sha"], c["closing"]) for c in commits] == [(sha, True)]


def test_fetch_resumes_and_stops_on_the_rate_limit(data_dirs, monkeypatch):
    calls = []

    def record(client, project, issue_id, rec, skip_github):
        calls.append(issue_id)
        if issue_id == "3":
            raise RateLimited(time.time() + 9999)
        if issue_id == "2":
            raise KeyError("bad issue")
        rec.update(issue={"key": issue_id}, github_done=True)
        return rec

    monkeypatch.setattr(fetch, "fetch_jira_record", record)
    stats = fetch.fetch_project(HADOOP, ["1", "2", "3", "4"], SimpleNamespace(gh_calls=0, gh_remaining=1))
    assert calls == ["1", "2", "3"]
    assert (stats["fetched"], stats["errors"]) == (1, 1) and stats["stopped"]
    assert fetch.load_raw(HADOOP, "1")["issue"] == {"key": "1"} and fetch.load_raw(HADOOP, "4") is None
    again = fetch.fetch_project(HADOOP, ["1"], SimpleNamespace(gh_calls=0, gh_remaining=1))
    assert again["already_cached"] == 1


def _node(number):
    return {"number": number, "createdAt": "2021-01-01T00:00:00Z", "title": "Final", "body": "now", "isDraft": False,
            "baseRefName": "main", "baseRefOid": "b", "headRefOid": "h", "mergedAt": None, "closedAt": None,
            "userContentEdits": {"totalCount": 2, "nodes": [{"editedAt": "2021-01-02T00:00:00Z", "diff": "now"},
                                                            {"editedAt": "2021-01-01T00:00:00Z", "diff": "first"}]},
            "timelineItems": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [
                {"__typename": "PullRequestCommit", "commit": {"oid": "c1", "committedDate": "d", "authoredDate": "d"}},
                {"__typename": "RenamedTitleEvent", "createdAt": "x", "previousTitle": "First", "currentTitle": "Final"}]}}


def test_submission_data_is_normalised_and_errors_are_retried_later():
    answer = {"data": {"repository": {"n1": _node(1), "n2": None, "n3": None}},
              "errors": [{"type": "NOT_FOUND", "path": ["repository", "n2"]},
                         {"type": "SERVER", "path": ["repository", "n3"]}]}
    got = submission._batched(SimpleNamespace(graphql=lambda q, v=None: answer), "o/r", [1, 2, 3], "pr")
    assert set(got) == {1, 2} and got[2] == {"missing": True}
    assert got[1]["title_at_creation"] == "First" and [v["body"] for v in got[1]["body_versions"]] == ["first", "now"]
    assert got[1]["commits"][0]["oid"] == "c1" and not got[1]["body_edits_truncated"]


def test_submission_files_round_trip(data_dirs):
    assert submission.load_sub(HADOOP, "1") is None
    submission.save_sub(HADOOP, "1", {"prs": {}, "x": "größer"})
    assert submission.load_sub(HADOOP, "1")["x"] == "größer"
    assert submission.wanted_prs(HADOOP, {"github_done": False}) == []
