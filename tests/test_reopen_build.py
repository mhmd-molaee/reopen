"""Labels, t*, the patch as it landed, and leakage: reopen_data/build.py and repos.py."""
import json
from datetime import timedelta

import pytest

from reopen_data import build, config, repos, review, submission
from reopen_data.build import ts

HADOOP, VSCODE = config.PROJECTS["hadoop"], config.PROJECTS["vscode"]


def day(n, hour=10):
    return f"2021-03-{n:02d}T{hour:02d}:00:00+00:00"


def status(when, frm, to, resolution=None):
    items = [{"field": "status", "from": frm, "to": to}]
    if resolution:
        items.append({"field": "resolution", "from": None, "to": resolution})
    return {"created": when, "author": "Ann", "items": items}


def comment(when, body):
    return {"author": "Ann", "created": when, "updated": when, "body": body}


def pr(number=5, created=day(2), merged=day(4), **kw):
    return {"repo": "apache/hadoop", "number": number, "html_url": "u", "title": "final title", "body": "final body",
            "author": "pat", "created_at": created, "closed_at": merged, "merged_at": merged, "merge_commit_sha": None,
            "base": {"ref": "trunk", "sha": "b"}, "head": {"ref": "x", "sha": "h"}, "files": ["A.java"],
            "diff": "diff --git a/A.java b/A.java\n", "diff_truncated": False, **kw}


def jira_record(changelog=(), comments=(), prs=None, **issue):
    prs = [pr()] if prs is None else prs
    return {"issue_id": "1", "github_done": True, "prs": prs,
            "pr_refs": [{"repo": p["repo"], "number": p["number"], "sources": ["remotelink"], "first_seen": None} for p in prs],
            "issue": {"key": "HADOOP-100", "html_url": "u", "created": day(1), "summary": "now", "description": "now",
                      "priority": "Major", "issuetype": "Bug", "labels": [], "components": ["fs"], "versions": ["1"],
                      "reporter": "Ann", "status": "Resolved", "resolution": "Fixed", "resolutiondate": day(5),
                      "changelog": list(changelog), "comments": list(comments), **issue}}


@pytest.fixture(autouse=True)
def _dirs(data_dirs, monkeypatch):
    # Most tests label a fix pushed without a PR; the direct_push exclusion has its own tests.
    monkeypatch.setattr(build, "EXCLUDE_JIRA_DIRECT_PUSH", False)


def build_jira(rec, use_repo=False):
    return build.build_jira(HADOOP, rec, use_repo)


CLOSED = status(day(5), "Open", "Resolved", "Fixed")


def test_a_fixed_issue_is_negative():
    out = build_jira(jira_record([CLOSED]))
    assert out["exclude_reason"] is None and out["label"]["reopened"] is False
    assert ts(out["t_star"]) == ts(day(4)) and out["fix_kind"] == "pr"   # t* is the merge


def test_a_reopen_after_the_fix_is_positive():
    out = build_jira(jira_record([CLOSED, status(day(9), "Resolved", "Reopened")]))
    assert out["label"]["reopened"] is True and out["label"]["n_reopens_after_fix"] == 1


def test_a_reopen_before_the_fix_landed_or_after_a_duplicate_closure_does_not_count():
    early = [status(day(1, 12), "Open", "Resolved", "Duplicate"), status(day(1, 13), "Resolved", "Reopened"), CLOSED]
    assert build_jira(jira_record(early))["label"]["reopened"] is False
    duplicate = [status(day(5), "Open", "Resolved", "Duplicate"), status(day(6), "Resolved", "Reopened")]
    assert build_jira(jira_record(duplicate))["label"]["reopened"] is False


def test_administrative_reopens_are_negative_but_recorded():
    quick = [CLOSED, status(day(9), "Resolved", "Reopened"),
             {**status(day(9), "Reopened", "Resolved", "Fixed"), "created": "2021-03-09T10:05:00+00:00"}]
    out = build_jira(jira_record(quick))
    assert (out["label"]["reopened"], out["label"]["reopened_incl_admin"]) == (False, True)
    assert out["label"]["reopens"][0]["admin_hints"] == ["quick_reclose"]
    backport = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")],
                           [comment(day(9), "Reopening to backport to branch-3")])
    assert build_jira(backport)["label"]["reopened"] is False


@pytest.mark.parametrize("body", ["Please help Chery Pick to branch-2.4.", "reopen to reassign", "cherrypick this"])
def test_more_administrative_comments(body):
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], [comment(day(9), body)])
    assert build_jira(rec)["label"]["reopened"] is False


def test_inputs_are_rolled_back_to_t_star():
    edits = [{"created": day(1, 12), "author": "Ann", "items": [{"field": "priority", "from": "Low", "to": "Minor"}]},
             {"created": day(4, 12), "author": "Ann", "items": [
                 {"field": "summary", "from": "then", "to": "now"}, {"field": "priority", "from": "Minor", "to": "Major"},
                 {"field": "Component", "from": None, "to": "fs"}, {"field": "Version", "from": "0", "to": "1"}]}, CLOSED]
    inputs = build_jira(jira_record(edits, [comment(day(3), "before"), comment(day(4, 12), "after")]))["inputs"]
    assert (inputs["summary"], inputs["priority"]) == ("then", "Minor")
    assert inputs["components"] == [] and inputs["affects_versions"] == ["0"]
    assert [c["body"] for c in inputs["comments"]] == ["before"]


def test_exclusions():
    assert build_jira(jira_record([CLOSED], prs=[]))["exclude_reason"] == "no_patch"
    waiting = {**jira_record([CLOSED]), "github_done": False}
    assert build_jira(waiting)["exclude_reason"] == "github_not_fetched"
    old = build_jira(jira_record([CLOSED], prs=[pr(created="2019-01-01T00:00:00Z", merged="2019-01-02T00:00:00Z")]))
    assert old["exclude_reason"] == "no_patch"          # an old PR that the discussion mentions


def test_t_star_is_not_before_the_issue():
    out = build_jira(jira_record([CLOSED], prs=[pr(created="2021-02-28T12:00:00Z", merged="2021-02-28T13:00:00Z")]))
    assert ts(out["t_star"]) == ts(day(1))


def test_title_and_description_as_they_were_at_the_merge():
    submission.save_sub(HADOOP, "1", {"prs": {"5": {
        "created_at": day(2), "title_at_creation": "first title", "body": "later", "commits": [],
        "renames": [{"at": day(3), "from": "first title", "to": "reviewed title"},
                    {"at": day(6), "from": "reviewed title", "to": "later"}],
        "body_versions": [{"edited_at": day(2), "body": "first"}, {"edited_at": day(3), "body": "reviewed"},
                          {"edited_at": day(6), "body": "later"}],
        "ready_for_review": [day(3)], "converted_to_draft": []}}})
    patch = build_jira(jira_record([CLOSED]))["inputs"]["patch"]
    assert (patch["title"], patch["body"], patch["opened_as_draft"]) == ("reviewed title", "reviewed", True)
    assert (patch["submission_state"], patch["text_source"]) == ("final_only_rest", "as_landed")
    assert (patch["created_at"], patch["landed_at"]) == (day(2), day(4))


def test_prior_prs_show_their_state_at_t_star():
    prs = [pr(), pr(4, created=day(1, 11), merged=None, closed_at=day(1, 12)), pr(6, created=day(3), merged=None),
           pr(7, created=day(4, 12), merged=None)]
    prior = build_jira(jira_record([CLOSED], prs=prs))["inputs"]["prior_prs"]
    assert [(p["number"], p["merged_by_t_star"], p["closed_by_t_star"]) for p in prior] == [(4, False, True),
                                                                                           (6, False, False)]


def test_the_review_discussion_up_to_the_merge_is_an_input():
    def said(when, body, who="rev"):
        return {"author": who, "created_at": when, "body": body}
    review.save_review(HADOOP, "1", {"issue_id": "1", "prs": {"apache/hadoop#5": {
        "comments": [said(day(3), "please add a test"), said(day(4, 11), "merged, thanks")],
        "reviews": [{"author": "rev", "state": "APPROVED", "submitted_at": day(3, 12), "body": ""},
                    {"author": "x", "state": "PENDING", "submitted_at": None, "body": ""}],
        "review_comments": [{**said(day(3), "null here?"), "path": "A.java", "line": 3}]}}})
    got = build_jira(jira_record([CLOSED]))["inputs"]["review"]
    assert got["fetched"] and [c["body"] for c in got["comments"]] == ["please add a test"]
    assert [r["state"] for r in got["reviews"]] == ["APPROVED"] and got["review_comments"][0]["path"] == "A.java"
    review.save_review(HADOOP, "1", {"issue_id": "1", "prs": {}})
    assert build_jira(jira_record([CLOSED]))["inputs"]["review"] == {
        "fetched": False, "comments": [], "reviews": [], "review_comments": []}


# ------------------------------------------------------------------ with a real git repository
@pytest.fixture
def history(git_repo):
    repo = git_repo("hadoop")
    base = repo.commit("base", {"A.java": "class A {}\n"}, "2021-02-01T00:00:00+00:00")
    repo.git("switch", "-q", "-c", "fix")
    submitted = repo.commit("first version", {"A.java": "class A { int x; }\n"}, day(2, 9))
    final = repo.commit("after review", {"A.java": "class A { int x; int y; }\n"}, day(3))
    repo.git("switch", "-q", "trunk")
    return repo, base, submitted, final


def _submission(*commits):
    return {"prs": {"5": {"created_at": day(2), "title_at_creation": "t", "body": "b", "body_versions": [],
                          "ready_for_review": [], "converted_to_draft": [],
                          "commits": [{"oid": o, "committed_at": c, "authored_at": a} for o, c, a in commits]}}}


def test_the_patch_is_what_was_pushed_by_the_merge(history):
    _, base, submitted, final = history
    submission.save_sub(HADOOP, "1", _submission((submitted, day(2, 9), day(2, 9)), (final, day(3), day(3))))
    patch = build_jira(jira_record([CLOSED]), use_repo=True)["inputs"]["patch"]
    assert (patch["base_sha"], patch["head_sha"], patch["submission_state"]) == (base, final, "exact")
    assert "int y" in patch["diff"]
    assert (patch["n_commits_at_submission"], patch["n_commits_at_t_star"], patch["n_commits_final"]) == (1, 2, 2)


def test_commits_pushed_after_the_merge_are_not_the_patch(history):
    _, base, submitted, final = history
    submission.save_sub(HADOOP, "1", _submission((submitted, day(2, 9), day(2, 9)), (final, day(6), day(6))))
    patch = build_jira(jira_record([CLOSED]), use_repo=True)["inputs"]["patch"]
    assert (patch["head_sha"], patch["submission_state"]) == (submitted, "exact")


def test_a_branch_that_merged_its_target_shows_only_its_own_change(history):
    repo, base, submitted, _ = history
    repo.git("switch", "-q", "trunk")
    repo.commit("someone else's work", {"B.java": "class B {}\n"}, day(2, 12))
    repo.git("switch", "-q", "fix")
    when = {"GIT_AUTHOR_DATE": day(3), "GIT_COMMITTER_DATE": day(3)}
    repo.git("merge", "-q", "--no-edit", "trunk", env=when)
    repo.push()
    merged = repo.git("rev-parse", "HEAD")
    final = repo.commit("after review", {"A.java": "class A { int x; int y; int w; }\n"}, day(3, 12))
    repo.git("switch", "-q", "trunk")
    repo.commit("work after the merge", {"C.java": "class C {}\n"}, day(5))
    submission.save_sub(HADOOP, "1", _submission((submitted, day(2, 9), day(2, 9)), (merged, day(3), day(3)),
                                                 (final, day(3, 12), day(3, 12))))
    patch = build_jira(jira_record([CLOSED]), use_repo=True)["inputs"]["patch"]
    assert patch["head_sha"] == final and patch["files"] == ["A.java"] and "int w" in patch["diff"]
    assert patch["base_sha"] == repo.git("rev-parse", "trunk~1")   # the trunk commit it merged


def test_a_diff_far_larger_than_githubs_falls_back_to_githubs(history):
    repo, base, *_ = history
    repo.git("switch", "-q", "-c", "other", base)
    other = repo.commit("another feature branch", {f"F{i}.java": "x\n" for i in range(10)}, day(2, 8))
    repo.git("switch", "-q", "-c", "fix2")
    mine = repo.commit("the fix, branched from the other branch", {"A.java": "class A { int v; }\n"}, day(2, 9))
    submission.save_sub(HADOOP, "1", _submission((other, day(2, 8), day(2, 8)), (mine, day(2, 9), day(2, 9))))
    patch = build_jira(jira_record([CLOSED]), use_repo=True)["inputs"]["patch"]
    assert patch["submission_state"] == "final_only_rest" and patch["files"] == ["A.java"]


def test_a_rebased_branch_falls_back_to_author_dates(history):
    _, _, submitted, final = history
    submission.save_sub(HADOOP, "1", _submission((submitted, day(6), day(2, 9)), (final, day(6), day(3))))
    patch = build_jira(jira_record([CLOSED]), use_repo=True)["inputs"]["patch"]
    assert (patch["head_sha"], patch["submission_state"]) == (final, "approx_rebased")


def test_a_direct_push(history):
    repo, base, *_ = history
    sha = repo.commit("HADOOP-100. Fix it\n\nDetails", {"A.java": "class A { int z; }\n"}, day(4))
    out = build_jira(jira_record([CLOSED], prs=[]), use_repo=True)
    patch = out["inputs"]["patch"]
    assert out["fix_kind"] == "commit" and ts(out["t_star"]) == ts(day(4))
    assert (patch["base_sha"], patch["head_sha"], patch["landed_as"]) == (base, sha, "direct_push")
    assert (patch["title"], patch["body"], patch["files"]) == ("HADOOP-100. Fix it", "Details", ["A.java"])


def test_a_backport_pr_after_a_direct_push_is_not_the_fix(history):
    repo, *_ = history
    sha = repo.commit("HADOOP-100. Fix it", {"A.java": "class A { int z; }\n"}, day(2))
    out = build_jira(jira_record([CLOSED], prs=[pr(created=day(6), merged=day(7))]), use_repo=True)
    assert out["fix_kind"] == "commit" and out["inputs"]["patch"]["sha"] == sha


def test_a_commit_that_names_its_pr_belongs_to_the_pr(history):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it (#5)", {"A.java": "class A { int z; }\n"}, day(4))
    out = build_jira(jira_record([CLOSED], prs=[pr(merged=None, closed_at=day(4))]), use_repo=True)
    assert out["fix_kind"] == "pr" and out["inputs"]["patch"]["landed_as"] == "commit_names_pr"
    assert ts(out["t_star"]) == ts(day(4))


FIRST, AGAIN = {"A.java": "class A { int z; }\n"}, {"A.java": "class A { int z; }\n", "B.java": "b\n"}


@pytest.mark.parametrize("body, second, reopened, exclude", [
    (None, FIRST, False, None),                                    # nobody gave a reason, the same patch went elsewhere
    ("Need to push to branch-3, too.", FIRST, False, None),
    ("It still crashes on an empty file.", FIRST, True, "reopen_unconfirmed"),   # a real problem, no new code
    ("Need to push to branch-3, too.", AGAIN, True, None),         # the second patch is not the first one
    ("Need to push to branch-3, too.", None, True, "reopen_unconfirmed"),        # nothing landed afterwards
])
def test_the_same_patch_on_another_branch_is_administrative(history, body, second, reopened, exclude):
    repo, *_ = history
    repo.git("branch", "branch-3")
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    if second:
        repo.git("switch", "-q", "branch-3")
        repo.commit("HADOOP-100. Fix it", second, day(10))
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], [comment(day(9), body)] if body else [], prs=[])
    out = build_jira(rec, use_repo=True)
    label = out["label"]
    assert (label["reopened"], label["reopened_incl_admin"], out["exclude_reason"]) == (reopened, True, exclude)
    assert label["reopens"][0]["admin_hints"] == ([] if reopened else ["same_patch_again"])


def test_a_reverted_patch_stays_a_reopen_even_if_it_lands_again(history):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    repo.commit('Revert "HADOOP-100. Fix it"', {"A.java": "class A {}\n"}, day(10))
    repo.commit("HADOOP-100. Fix it", FIRST, day(11))
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], prs=[])
    out = build_jira(rec, use_repo=True)
    assert out["label"]["reopened"] is True and out["exclude_reason"] is None


def test_a_reopen_unconfirmed_is_excluded_and_a_new_pr_keeps_it(history):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    reopened = [CLOSED, status(day(9), "Resolved", "Reopened"), status(day(12), "Reopened", "Resolved", "Fixed")]
    assert build_jira(jira_record(reopened, prs=[]), use_repo=True)["exclude_reason"] == "reopen_unconfirmed"
    follow_up = pr(number=6, created=day(10), merged=day(11), diff="+ a new guard")
    out = build_jira(jira_record(reopened, prs=[follow_up]), use_repo=True)
    assert out["label"]["reopened"] is True and out["exclude_reason"] is None
    assert build_jira(jira_record(reopened))["exclude_reason"] is None                # no clone: not checked
    elsewhere = pr(number=7, repo="apache/hadoop-thirdparty", created=day(10), merged=day(11),
                   diff=repos.git(HADOOP, "show", "--format=", repo.git("rev-parse", "HEAD")))     # same change, other repo
    assert build_jira(jira_record(reopened, prs=[elsewhere]), use_repo=True)["exclude_reason"] is None
    linked = reopened + [{"created": day(9, 11), "author": "Ann", "items": [{"field": "Link", "to": "is broken by HADOOP-7"}]}]
    assert build_jira(jira_record(linked, prs=[]), use_repo=True)["exclude_reason"] is None   # a follow-up issue


def _roster(*rows):
    config.ROSTER_DIR.mkdir(parents=True, exist_ok=True)
    (config.ROSTER_DIR / "linked.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_a_later_bug_linked_as_caused_by_the_fix_is_positive():
    _roster({"key": "HADOOP-200", "issuetype": "Bug", "created": day(20)},
            {"key": "HDFS-9", "issuetype": "Bug", "created": day(21)},
            {"key": "HADOOP-201", "issuetype": "Improvement", "created": day(20)},
            {"key": "HADOOP-50", "issuetype": "Bug", "created": day(3)})
    def links(*pairs):
        return [{"type": kind, "outward": key, "inward": None} for kind, key in pairs]
    out = build_jira(jira_record([CLOSED], issuelinks=links(("Regression", "HADOOP-200"), ("Problem/Incident", "HDFS-9"))))
    lab = out["label"]
    assert out["exclude_reason"] is None and lab["reopened"] is True and lab["reopened_status"] is False
    assert [(c["key"], c["link"]) for c in lab["caused_later"]] == [("HADOOP-200", "Regression"), ("HDFS-9", "Problem/Incident")]
    assert lab["n_reopens_after_fix"] == 0
    for rest in (links(("Regression", "HADOOP-201")),                      # an improvement, not a failure
                 links(("Regression", "HADOOP-50")),                       # filed before the merge
                 links(("Reference", "HADOOP-200")),                       # not a breakage link
                 [{"type": "Regression", "outward": None, "inward": "HADOOP-200"}],   # it broke this one
                 links(("Regression", "HADOOP-999"))):                     # not in the roster
        assert build_jira(jira_record([CLOSED], issuelinks=rest))["label"]["reopened"] is False


def test_a_caused_bug_confirms_a_reopen(history):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    _roster({"key": "HADOOP-200", "issuetype": "Bug", "created": day(20)})
    reopened = [CLOSED, status(day(9), "Resolved", "Reopened"), status(day(12), "Reopened", "Resolved", "Fixed")]
    caused = [{"type": "Regression", "outward": "HADOOP-200", "inward": None}]
    out = build_jira(jira_record(reopened, prs=[], issuelinks=caused), use_repo=True)
    assert out["exclude_reason"] is None and out["label"]["reopened"] is True


@pytest.mark.parametrize("body, author, kept", [
    ("Reverted on branch-3, it broke the build.", "Ann", True),
    ("We need to merge https://github.com/apache/hadoop-thirdparty/pull/41 as well", "Ann", True),
    ("User 'pat' has created a pull request for this issue:\nhttps://github.com/apache/hadoop/pull/9", "ASF GitHub Bot", False),
    ("Reopening to add the CVE details.", "Ann", False),
])
def test_a_comment_can_confirm_a_reopen(history, body, author, kept):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    said = {**comment(day(9, 11), body), "author": author}
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], [said], prs=[])
    assert (build_jira(rec, use_repo=True)["exclude_reason"] is None) == kept


def test_a_revert_just_before_the_reopen_confirms_it(history):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    repo.commit('Revert "HADOOP-100. Fix it"', {"A.java": "class A {}\n"}, day(9, 9))
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], prs=[])
    out = build_jira(rec, use_repo=True)
    assert out["label"]["reopened"] is True and out["exclude_reason"] is None


def test_repo_helpers(history):
    repo, base, submitted, _ = history
    tip = repo.commit("HADOOP-1005 other\nHADOOP-100", {"dir/größe.txt": "héllo:1\n"}, day(8))
    assert [c["sha"] for c in repos.find_commits(HADOOP, "hadoop-100")] == [tip]
    assert repos.find_commits(HADOOP, "HADOOP-10") == []
    assert repos.read_file(HADOOP, tip, "dir/größe.txt") == "héllo:1\n"
    assert repos.read_file(HADOOP, tip, "no") is None
    assert repos.grep(HADOOP, base, "class", ["*.java"]) == [("A.java", 1, "class A {}")]
    assert repos.existing_commits(HADOOP, [base, "f" * 40, None]) == {base}
    assert repos.has_commit(HADOOP, base) and not repos.has_commit(HADOOP, "")
    assert repos.rev_parse(HADOOP, "nothing") is None
    assert repos.range_diff(HADOOP, base, submitted)["files"] == ["A.java"]
    assert repos.range_diff(HADOOP, base, submitted, max_chars=10)["diff_truncated"]


# ------------------------------------------------------------------ VS Code
def vscode_record(*timeline):
    commit = {"sha": "c" * 40, "committed_at": "2021-03-02T10:00:00Z", "message": "Fix #7\n\nmore", "parents": ["p"],
              "files": ["a.ts"], "diff": "d", "diff_truncated": False}
    return {"issue_id": "7", "github_done": True, "prs": [], "commits": [commit], "pr_refs": [], "commit_refs": [{}],
            "issue": {"number": 7, "html_url": "u", "title": "now", "body": "now", "author": "rita", "state": "closed",
                      "created_at": "2021-03-01T10:00:00Z", "timeline": list(timeline)}}


def ev(name, n, **kw):
    return {"event": name, "created_at": f"2021-03-{n:02d}T10:00:00Z", "actor": "ann", **kw}


def test_vscode_label_and_rollback():
    submission.save_sub(VSCODE, "7", {"prs": {}, "issue_body": {"truncated": False, "versions": [
        {"edited_at": "2021-03-01T10:00:00Z", "body": "then"}, {"edited_at": "2021-03-05T10:00:00Z", "body": "now"}]}})
    out = build.build_github(VSCODE, vscode_record(
        ev("labeled", 1, label="bug"), ev("commented", 1, body="early"), ev("closed", 2), ev("labeled", 4, label="late"),
        ev("renamed", 4, rename={"from": "then", "to": "now"}), ev("commented", 4, body="late"), ev("reopened", 6),
        ev("referenced", 8, commit_id="d" * 40, commit_url="https://api.github.com/repos/microsoft/vscode/commits/d")), False)
    assert out["label"]["reopened"] is True and out["exclude_reason"] is None and out["key"] == "#7" and out["fix_kind"] == "commit"
    inputs = out["inputs"]
    assert (inputs["summary"], inputs["description"], inputs["labels"]) == ("then", "then", ["bug"])
    assert [c["body"] for c in inputs["comments"]] == ["early"]


def test_vscode_reopen_closed_again_without_code_is_excluded():
    out = build.build_github(VSCODE, vscode_record(ev("closed", 2), ev("reopened", 6), ev("closed", 9)), False)
    assert out["label"]["reopened"] is True and out["exclude_reason"] == "reopen_unconfirmed"
    assert out["inputs"] is None


def test_vscode_closure_as_not_planned_or_duplicate_is_no_fix():
    for closed, extra in ((ev("closed", 3, state_reason="not_planned"), []),
                          (ev("closed", 3), [ev("labeled", 3, label="*duplicate")])):
        out = build.build_github(VSCODE, vscode_record(closed, *extra, ev("reopened", 6)), False)
        assert out["label"]["reopened"] is False


def test_closing_keywords_need_the_exact_number():
    kw = build._closing_kw("microsoft/vscode", 7)
    assert kw.search("Fixes #7.") and kw.search("closes microsoft/vscode#7") and kw.search("Resolve: #7")
    assert not kw.search("Fixes #71") and not kw.search("see #7")


def test_closure_after_the_fix():
    t0 = ts(day(5))
    closures = [{"time": t0 - timedelta(hours=1)}, {"time": t0 + timedelta(days=2)}]
    assert build._closure_after(closures, [], t0) == closures[0]["time"]
    assert build._closure_after(closures, [{"time": t0 - timedelta(minutes=5)}], t0) == closures[1]["time"]
    assert build._closure_after([], [], t0) is None


def test_build_project_writes_every_issue_and_skips_broken_ones():
    raw = config.RAW_DIR / "hadoop"
    raw.mkdir(parents=True)
    (raw / "1.json").write_text(json.dumps(jira_record([CLOSED], summary="größer")), encoding="utf-8")
    (raw / "2.json").write_text(json.dumps({"issue_id": "2", "missing": True}), encoding="utf-8")
    (raw / "3.json").write_text(json.dumps({"issue_id": "3", "issue": {}}), encoding="utf-8")
    stats = build.build_project(HADOOP, use_repo=False)
    assert (stats["built"], stats["skipped"], stats["usable"]) == (1, 2, 1)
    (line,) = (config.PROCESSED_DIR / "hadoop.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["inputs"]["summary"] == "größer"


@pytest.mark.parametrize("text,base,expected", [
    ("This breaks branch-2 compilation. Let me push an addendum.", "master", True),
    ("This fails TestShadeSaslAuthenticationProvider on branch-2.\r\n\r\nNeed an addendum.", "master", True),
    ("Results for branch branch-2.4\n\t[build #322 on builds.a.o]: (x) -1 overall", "master", True),
    ("Reopening while we resolve the branch-2.6 compatibility issue flagged on the 2.6.1rc0 VOTE thread", "master", True),
    ("we're preparing for the 2.5.3 release and I found a back-compatible issue", "master", True),
    # the failure is on the main branch, or on the fix's own branch
    ("Results for branch master\n\t[build #638 on builds.a.o]: (x) -1 overall", "master", False),
    ("Reopen for reverting first as it fails a bunch of UTs... https://ci.example/job/HBase%20Nightly/job/master/504/ "
     "Not sure if it affects branch-2", "master", False),
    ("This breaks TestFoo on branch-2 and fails on master too.", "master", False),
    ("The pre commit job on branch-2 is failing because of the enforcer rule", "branch-2", False),
    # no branch named, or numbers that are not versions of a branch
    ("It introduces NPE in TestReplicationSource.testTerminateClearsBuffer.", "master", False),
    ("[ERROR] TestExportSnapshot Time elapsed: 93.988 s <<< ERROR!", "branch-2", False),
    ("I can neither reproduce the problem in VSC 1.11.2 nor verify the fix", "main", False),
    # a commit fix: its branch is unknown
    ("This breaks branch-2 compilation.", None, False),
])
def test_other_branch_failure(text, base, expected):
    assert build.other_branch_failure(text, base) is expected


def test_other_branch_only_needs_every_real_reopen():
    def reopen(body, hints=()):
        return {"author": "a", "admin_hints": list(hints), "context": [{"author": "a", "body": body}]}
    branch = "This breaks branch-2 compilation."
    real = "The fix is incomplete: the other caller still throws."
    assert build.other_branch_only([reopen(branch)], "master")
    assert not build.other_branch_only([reopen(branch), reopen(real)], "master")
    # an administrative reopen does not count either way
    assert build.other_branch_only([reopen(branch), reopen(real, ["quick_reclose"])], "master")
    assert not build.other_branch_only([reopen(branch, ["admin_comment"])], "master")
    # a reopen by someone else falls back to all nearby comments
    other = {"author": "b", "admin_hints": [], "context": [{"author": "c", "body": branch}]}
    assert build.other_branch_only([other], "master")


def test_a_revert_that_failed_only_outside_the_patch_is_excluded(history, monkeypatch):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    repo.commit('Revert "HADOOP-100. Fix it"', {"A.java": "class A {}\n"}, day(9, 9))
    monkeypatch.setattr(build, "_REVERTS", {"HADOOP-100": "reopen_environment"})
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], prs=[])
    assert build_jira(rec, use_repo=True)["exclude_reason"] == "reopen_environment"
    monkeypatch.setattr(build, "_REVERTS", {"HADOOP-7": "reopen_environment"})
    assert build_jira(rec, use_repo=True)["exclude_reason"] is None


def test_a_listed_revert_whose_fix_caused_a_later_bug_stays_positive(history, monkeypatch):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    repo.commit('Revert "HADOOP-100. Fix it"', {"A.java": "class A {}\n"}, day(9, 9))
    monkeypatch.setattr(build, "_REVERTS", {"HADOOP-100": "reopen_revert_undone"})
    _roster({"key": "HADOOP-200", "issuetype": "Bug", "created": day(20)})
    caused = [{"type": "Regression", "outward": "HADOOP-200", "inward": None}]
    rec = jira_record([CLOSED, status(day(9), "Resolved", "Reopened")], prs=[], issuelinks=caused)
    out = build_jira(rec, use_repo=True)
    assert out["exclude_reason"] is None and out["label"]["reopened"] is True


def test_the_spark_revert_labels_are_well_formed():
    import csv
    with open(build.REVERT_LABELS, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and len({r["key"] for r in rows}) == len(rows)
    assert all(r["revert_class"] in build.REVERT_EXCLUDE and r["evidence"].strip() for r in rows)
    assert set(build.POST_SPLIT_EXCLUDE) == {"reopen_environment", "reopen_revert_undone", "direct_push"}


def test_a_jira_direct_push_is_excluded_after_the_split(history, monkeypatch):
    repo, *_ = history
    repo.commit("HADOOP-100. Fix it", FIRST, day(4))
    monkeypatch.setattr(build, "EXCLUDE_JIRA_DIRECT_PUSH", True)
    out = build_jira(jira_record([CLOSED], prs=[]), use_repo=True)
    assert out["fix_kind"] == "commit" and out["exclude_reason"] == "direct_push"
    assert out["t_star"] and "reopened" in out["label"]          # t* and label kept: the split needs them
    assert "direct_push" in build.POST_SPLIT_EXCLUDE


def test_a_jira_pr_fix_is_not_a_direct_push(history, monkeypatch):
    monkeypatch.setattr(build, "EXCLUDE_JIRA_DIRECT_PUSH", True)
    out = build_jira(jira_record([CLOSED]), use_repo=True)
    assert out["fix_kind"] == "pr" and out["exclude_reason"] is None
