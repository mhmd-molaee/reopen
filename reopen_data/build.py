"""Turn raw fetched records into labelled, leakage-filtered examples.

Label (CLAUDE.md rules):
  * positive = at least one reopen that happens AFTER the fix (PR merge or fix
    commit) and that follows a closure whose resolution was a real fix
    (reopens after Duplicate / Invalid / Won't Fix / not_planned don't count).
  * a reopen counts only if something confirms that the fix fell short (see
    `confirmed`): new code, a revert of the fix, or a follow-up issue. Without
    any of them nobody can tell whether the fix was wrong (such issues are often
    closed again as fixed), and the issue is excluded as `reopen_unconfirmed`.
  * an issue whose every real reopen reports a failure on another branch than the
    one the fix PR targeted ("This breaks branch-2 compilation", a branch-2.6
    compatibility problem found at a release vote) is excluded as
    `reopen_other_branch`: what failed is the backported copy, a different change
    against different code, not the patch the predictor sees (team decision, Dec 19 2026).
  * Jira: an issue whose fix caused a later bug is positive too, reopened or not
    (team decision, Dec 19 2026; see `caused_later`). Projects often file the
    breakage as a new issue linked "breaks" (Regression) or "causes"
    (Problem/Incident) instead of reopening: HBASE-27325 "is broken by" HBASE-27270.
    Such a link also confirms the fix fell short, so it saves an issue from
    `reopen_unconfirmed`.
  * Spark: a reverted fix whose revert reason is a failure outside what the patch
    and its base revision show is excluded as `reopen_environment` (another
    branch, a non-default build profile or Scala/Hadoop cross-build, another
    Python/pandas version or OS, the CI/release/dev-tool machinery itself, an
    upstream bug, a change merged after the PR's base); a revert that was itself
    reverted because the fix was not at fault is excluded as `reopen_revert_undone`.
    The reasons were read from the reopen comments, the revert commits and the fix
    PR's comments after the merge, one by one (reopen_data/labels/spark_reverts.csv,
    Dec 20 2026). An issue whose fix also caused a later bug stays positive. These
    two exclusions are applied after the temporal split (`POST_SPLIT_EXCLUDE`), so
    the split boundaries, and the train/val/test membership of every other
    instance, do not move.
  * Jira only: a fix pushed straight to a branch, with no PR (fix_kind "commit"), is
    excluded as `direct_push` (team decision, Dec 20 2026), also after the split.
    They were 117 Spark, 152 HBase, 105 Hadoop and 736 Cassandra instances. VS
    Code's direct pushes are kept, and its baselines train separate models for direct
    pushes and PRs (baseline_comparison/common.py `GROUPS`).
Prediction point t* = acceptance of the fix (team decision, Dec 2026; it was the
PR's submission before):
  * fix_kind "pr": when the fix PR landed: its merge, or the commit that landed
    it (Spark's merge script, Cassandra committers pushing a reviewed PR by
    hand). The patch is the PR as it stood then (the last commit pushed by that
    time, title and description as edited by then), and the PR's review
    discussion up to that time is an input (inputs.review, from data/raw_review/).
  * fix_kind "commit": a fix pushed straight to a branch; t* is the commit time.
  t* is never before the issue was filed.
Inputs are reconstructed as of t*: comments posted later are dropped and
edited fields (summary, description, priority, labels, ...) are rolled back.
The cutoff is defined the same way for positives and negatives.
Issues without a patch (no linked PR or fix commit) get no inputs and an
`exclude_reason`; they stay in the output only for label statistics.
"""
from __future__ import annotations

import csv
import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

from . import bots, config, repos
from .config import Project
from .fetch import load_raw
from .review import load_review, pr_key
from .submission import load_sub

log = logging.getLogger(__name__)

FIX_BEFORE_CLOSE_SLACK = timedelta(days=1)
PR_REF_RE = re.compile(r"(?:\(#|closes #|pull request #|/pull/)(\d+)", re.I)  # commit message -> its PR
REVIEWED_PR_CLOSE_SLACK = timedelta(days=1)  # committers close the PR shortly before pushing it by hand
FIX_BEFORE_ISSUE_SLACK = timedelta(days=1)   # fixes can predate the issue a little (issue filed to document it)
LABEL_SETTLE = timedelta(minutes=10)     # bots label an issue just after closing it
GH_NON_FIX_LABELS = {"duplicate", "invalid", "wontfix", "won't fix", "not planned", "question"}
DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)

# Reopens that don't signal a failed fix: "Reopen for backport to branch-2",
# "Reopening to change issue type", or a reopen that is re-closed within minutes.
QUICK_RECLOSE = timedelta(minutes=10)
REOPEN_CONTEXT_WINDOW = timedelta(hours=1)
_META = r"(?:issue ?type|fix ?versions?|release ?notes?|resolution|components?|labels?|title|assignee)"
_EDIT = r"(?:chang|updat|set|correct|add|fix|amend)\w*"
ADMIN_REOPEN_RE = re.compile(
    rf"back-?por|\bche?r+y[- ]?pick|\bport(?:ing)? (?:it )?to\b|re-?open\w* to re-?assign|"
    rf"{_EDIT}\b.{{0,40}}\b{_META}|{_META}\b.{{0,40}}\b{_EDIT}",
    re.I | re.S)
# "Need to push to branch-2, too", "going to pull in to 3.3.3": a backport in other words. Too vague
# alone, so it counts only when the same patch did land again (see same_patch_again).
OTHER_BRANCH_RE = re.compile(
    r"back-?por|\b(?:pull|push|commit|merg|land|target|appl)\w*\b.{0,80}?(?:\bbranch|\b\d+\.\d+\.\d+)", re.I | re.S)


def _diff_lines(diff: str) -> str:
    return "\n".join(l for l in diff.split("\n") if l[:1] in ("+", "-") and not l.startswith(("+++ ", "--- ")))


# A reopen reports a failure on another branch than the fix's own: the reopener names a release
# branch (or a release / RC / vote) next to a failure word, and does not say it fails on the main
# branch too. Nightly reports ("Results for branch branch-2.4") name the failed branch directly.
MAIN_BRANCHES = {"master", "trunk", "main"}
_BRANCH = (r"(?:\bbranch-\d[\w.\-]*|\bbranch-[a-z]\w*|\b\d+\.\d+(?:\.\d+)?(?:rc\d+)?"
           r"(?= ?(?:release|rc|vote|branch|line\b))|release branch|(?:older|other|lower|maintenance|release) branch(?:es)?)")
_FAIL = r"(?:fail|break|broke|compil|error|incompatib|compatib|IA\.Public|problem|not (?:build|compile))"
BRANCH_RE = re.compile(_BRANCH, re.I)
OTHER_BRANCH_FAIL_RE = re.compile(rf"{_BRANCH}[^.\n]{{0,80}}{_FAIL}|{_FAIL}[^.\n]{{0,80}}{_BRANCH}", re.I)
MAIN_FAILS_RE = re.compile(r"job/(?:master|trunk|main)/|(?:fail|break|broke)\w*[^.\n]{0,40}\bon (?:master|trunk)\b|"
                           r"\b(?:master|trunk)\b[^.\n]{0,30}(?:fail|break|broke)", re.I)
NIGHTLY_BRANCH_RE = re.compile(r"Results for branch ([\w.\-]+)", re.I)


def other_branch_failure(text: str, base_ref: str | None) -> bool:
    """Whether a reopen reason reports a failure only on another branch than `base_ref`, the branch
    the fix PR targeted. Unknown for a fix pushed as a commit (no `base_ref`): False."""
    base = (base_ref or "").lower()
    if not base:
        return False
    nightly = [b.lower() for b in NIGHTLY_BRANCH_RE.findall(text)]
    if nightly:
        return any(b not in MAIN_BRANCHES and b != base for b in nightly)
    m = OTHER_BRANCH_FAIL_RE.search(text)
    if not m or MAIN_FAILS_RE.search(text):
        return False
    named = {x.group(0).lower() for x in BRANCH_RE.finditer(m.group(0))}
    return not (base and base not in MAIN_BRANCHES and all(base in b or b in base for b in named))


def _reopen_reason(r: dict) -> str:
    """The reopener's own comments around the reopen, else all nearby comments."""
    ctx = r.get("context", [])
    own = [c for c in ctx if r.get("author") and c["author"] == r["author"]]
    return "\n".join(c["body"] or "" for c in (own or ctx))


def other_branch_only(counted: list[dict], base_ref: str | None) -> bool:
    """Mark each reopen's `other_branch`; True if every real (non-administrative) reopen is one."""
    for r in counted:
        r["other_branch"] = other_branch_failure(_reopen_reason(r), base_ref)
    real = [r for r in counted if not r["admin_hints"]]
    return bool(real) and all(r["other_branch"] for r in real)


FOLLOW_UP_WINDOW = timedelta(days=14)
# A person reports a revert, or points to a pull request with more work (bot notices do not count).
FOLLOW_UP_COMMENT_RE = re.compile(r"\brevert|github\.com/[\w.-]+/[\w.-]+/pull/\d+", re.I)


def confirmed(project: Project, fix_time: datetime, reopen: datetime, commits: list[dict],
              prs: list[tuple[dict, datetime]], referenced: list[tuple[datetime, str]] = (),
              follow_ups: list[datetime] = (), comments: list[dict] = ()) -> bool:
    """Whether something shows that the fix fell short, around a reopen at `reopen`:
      * a revert of a fix commit, at any time after the fix;
      * new code from a day before the reopen on: a commit or a merged PR, in any repository, that is
        not a copy (backport, cherry-pick) of earlier code. A commit missing from the clone counts as
        new, because it cannot be compared;
      * a link to another issue, or a reference from one, within two weeks of the reopen (follow-up);
      * a human comment in that time that reports a revert or links a pull request.
    `prs` are (PR, time it landed); `referenced` are (time, sha) of commits that mention the issue."""
    if any((c.get("subject") or c.get("message") or "").lower().startswith("revert")
           and ts(c["committed_at"]) > fix_time for c in commits):
        return True
    start = max(reopen - timedelta(days=1), fix_time)
    if any(start < at <= reopen + FOLLOW_UP_WINDOW for at in follow_ups):
        return True
    if any(start < c["time"] <= reopen + FOLLOW_UP_WINDOW and not bots.is_bot(c["author"], c["body"])
           and FOLLOW_UP_COMMENT_RE.search(c["body"] or "") for c in comments):
        return True

    def lines(sha):
        return (repos.changed_lines(project, sha) or None) if repos.has_commit(project, sha) else None
    own = project.github_repo.lower()
    items = [(ts(c["committed_at"]), own, lines(c["sha"])) for c in commits]
    items += [(at, (p.get("repo") or "?").lower(), _diff_lines(p.get("diff") or "") or None) for p, at in prs]
    items += [(at, own, lines(sha)) for at, sha in referenced]
    # A copy within the same repository is a backport; the same change in another repository is new work.
    return any(at > start and (x is None or all((r, y) != (repo, x) for t, r, y in items if t < at))
               for at, repo, x in items)


def same_patch_again(project: Project, commits: list[dict], when: datetime) -> bool:
    """After `when`, the issue got only commits that repeat an earlier one line for line, and none
    was ever reverted: the patch was right and only went to another branch."""
    after = [c for c in commits if ts(c["committed_at"]) > when]
    if not after or any(c["subject"].lower().startswith("revert") for c in commits):
        return False
    before = {repos.changed_lines(project, c["sha"]) for c in commits if ts(c["committed_at"]) <= when} - {""}
    return all(repos.changed_lines(project, c["sha"]) in before for c in after)


def classify_reopens(reopens: list[dict], closures: list[dict], comments: list[dict], repeated=None) -> None:
    """Annotate each reopen with nearby comments and administrative-reopen hints.
    `comments` items: {"time", "author", "body"}. Context is post-fix text: label-side only.
    `repeated(time)` tells whether only the same patch followed that time (Jira projects)."""
    for r in reopens:
        near = [c for c in comments if abs(c["time"] - r["time"]) <= REOPEN_CONTEXT_WINDOW]
        r["context"] = [{"author": c["author"], "time": iso(c["time"]), "body": c["body"][:1000]} for c in near]
        reclose = next((c["time"] for c in closures if c["time"] > r["time"]), None)
        hints = []
        if reclose and reclose - r["time"] <= QUICK_RECLOSE:
            hints.append("quick_reclose")
        own = [c for c in near if r.get("author") and c["author"] == r["author"]] or \
              [c for c in near if c["time"] >= r["time"] - timedelta(minutes=5)][:1]
        if any(ADMIN_REOPEN_RE.search(c["body"]) for c in own):
            hints.append("admin_comment")
        if repeated and (not near or any(OTHER_BRANCH_RE.search(c["body"]) for c in near)) and repeated(r["time"]):
            hints.append("same_patch_again")
        r["admin_hints"] = hints


def ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def iso(d: datetime | None) -> str | None:
    return d.isoformat() if d else None


def _closing_kw(repo: str, number: int) -> re.Pattern:
    ref = rf"(?:https://github\.com/{re.escape(repo)}/issues/|{re.escape(repo)}#|#){number}(?!\d)"
    return re.compile(rf"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b[:\s]+{ref}", re.I)


def _is_fix(res: str | None) -> bool:
    return res in config.FIX_RESOLUTIONS


def _version_at(versions: list[dict], t: datetime, current: str) -> str:
    """Text as of `t` from an edit history (oldest first); `current` if never edited."""
    if not versions:
        return current
    before = [v for v in versions if ts(v["edited_at"]) <= t]
    return (before[-1] if before else versions[0])["body"]


# ======================================================================= t* and the patch
def _primary_fix(fix_prs: list[dict], fix_commits: list[dict], all_prs: list[dict],
                 sub: dict | None) -> tuple[str | None, dict | None, str | None, datetime | None]:
    """The fix whose acceptance is t*: (fix_kind, PR or commit, how it landed, when it landed).

    A fix commit belongs to a PR when its message names the PR (Spark's merge
    script: "Closes #N"; squash merges: "(#N)"), it is the PR's merge commit, or
    it is one of the PR's own commits; the PR then landed when that commit did.
    This keeps a backport PR opened after the fix had already landed from being
    taken as the fix. A remaining commit was still reviewed as a PR if a linked
    PR was open when it landed and was closed unmerged (Cassandra committers
    push reviewed patches by hand); the earliest such PR is the submission.
    Otherwise the commit was a direct push.
    """
    by_num = {p["number"]: p for p in all_prs}
    pr_oids = set()
    for p in all_prs:
        pr_oids.add(p.get("merge_commit_sha"))
        pr_oids |= {c["oid"] for c in ((sub or {}).get("prs", {}).get(str(p["number"])) or {}).get("commits", [])}
    landed = {p["number"]: (p["_fix_at"], "pr_merged") for p in fix_prs}
    direct = []
    for c in fix_commits:
        t = ts(c["committed_at"])
        refs = [int(n) for n in PR_REF_RE.findall(c.get("message") or c.get("subject") or "") if int(n) in by_num]
        if refs:
            if refs[0] not in landed or t < landed[refs[0]][0]:
                landed[refs[0]] = (t, "commit_names_pr")
        elif c["sha"] not in pr_oids:
            direct.append(c)
    first_pr = min(landed.items(), key=lambda kv: kv[1][0]) if landed else None
    first_direct = min(direct, key=lambda c: c["committed_at"]) if direct else None
    if first_pr and (first_direct is None or first_pr[1][0] <= ts(first_direct["committed_at"])):
        return "pr", by_num[first_pr[0]], first_pr[1][1], first_pr[1][0]
    if first_direct:
        t = ts(first_direct["committed_at"])
        reviewed = [p for p in all_prs if not p.get("merged_at") and ts(p["created_at"]) < t
                    and (not p.get("closed_at") or ts(p["closed_at"]) >= t - REVIEWED_PR_CLOSE_SLACK)]
        if reviewed:
            return "pr", min(reviewed, key=lambda p: p["created_at"]), "reviewed_pr_committed_by_hand", t
        return "commit", first_direct, "direct_push", t
    return None, None, None, None


def _head_at(commits: list[dict], t: datetime, local: set[str]) -> tuple[str | None, str | None]:
    """Last commit pushed by `t`. Exact: committer date <= t. If history was rewritten
    later (rebase/amend reset committer dates), approximate by author date, which a
    rebase keeps: those commits are the submitted work, rebased."""
    for state, key in (("exact", "committed_at"), ("approx_rebased", "authored_at")):
        for c in reversed([c for c in commits if ts(c[key]) <= t]):
            if c["oid"] in local:
                return c["oid"], state
    return None, None


def _title_at(sub_pr: dict, t: datetime) -> str:
    title = sub_pr["title_at_creation"]
    for r in sorted(sub_pr.get("renames") or [], key=lambda r: r["at"]):
        if ts(r["at"]) <= t:
            title = r["to"]
    return title


def _much_larger(files: list[str], github_files: list[str] | None) -> bool:
    return bool(github_files) and len(set(files)) > 2 * len(set(github_files)) + 5


def _merged_upstream_base(project: Project, pr: dict, head: str, t: datetime) -> str | None:
    """For a branch that merged its target branch during review: where the two last met, so that
    the diff is the PR's own change (GitHub's "Files changed"), not everything the merges brought in.
    The target branch is taken as it was just before t*; if it is not in the clone, the PR's base
    commit from the REST API is used."""
    ref = f"refs/heads/{pr['base']['ref']}"
    target = repos.git(project, "rev-list", "-1", "--first-parent", f"--before={(t - timedelta(seconds=1)).isoformat()}", ref,
                       check=False).strip() or pr["base"]["sha"]
    mb = repos.git(project, "merge-base", target, head, check=False).strip()
    return mb if mb and mb != head else None


def _pr_patch(project: Project, pr: dict, sub_pr: dict | None, use_repo: bool,
              landed: datetime | None) -> tuple[datetime, dict]:
    """The PR as it stood when it landed (t*)."""
    sub_pr = sub_pr if sub_pr and not sub_pr.get("missing") else None
    created = ts((sub_pr or pr)["created_at"])
    t = max(landed, created) if landed else created
    patch = {"kind": "pr", "repo": pr["repo"], "number": pr["number"], "url": pr.get("html_url"),
             "author": pr.get("author"), "created_at": iso(created), "landed_at": iso(t),
             "base_ref": pr["base"]["ref"]}
    if sub_pr:
        patch["title"] = _title_at(sub_pr, t)
        patch["body"] = _version_at(sub_pr["body_versions"], t, sub_pr["body"])
        patch["text_source"] = "as_landed"
        patch["opened_as_draft"] = bool(sub_pr["ready_for_review"]) and (
            not sub_pr["converted_to_draft"] or sub_pr["ready_for_review"][0] < sub_pr["converted_to_draft"][0])
    else:
        patch.update(title=pr["title"], body=pr["body"], text_source="final_may_be_edited")

    head = state = base = None
    commits = (sub_pr or {}).get("commits") or []
    if use_repo:
        local = repos.existing_commits(project, [c["oid"] for c in commits])
        if commits:
            head, state = _head_at(commits, t, local)
        if head is None:
            head = repos.rev_parse(project, f"refs/pull/{pr['number']}/head")
            state = "final_only" if head else None
        if head:
            # The commit the PR was branched from: parent of its earliest commit we have,
            # else where the branch meets the base branch.
            first = next((c["oid"] for c in commits if c["oid"] in local), None)
            base = repos.rev_parse(project, f"{first}^") if first else None
            if not base:
                mb = repos.git(project, "merge-base", pr["base"]["sha"], head, check=False).strip()
                base = mb if mb and mb != head else None
            if base and repos.git(project, "rev-list", "--merges", "-1", f"{base}..{head}", check=False).strip():
                base = _merged_upstream_base(project, pr, head, t) or base
    if head and base:
        patch.update(repos.range_diff(project, base, head))
        if _much_larger(patch["files"], pr.get("files")) and pr.get("diff"):
            # The branch point is wrong (e.g. a branch started from another feature branch): at the
            # merge, GitHub's final diff is the patch as merged.
            state = "final_only_rest"
            patch.update(diff=pr["diff"], files=pr["files"], diff_truncated=pr["diff_truncated"])
    else:  # no local git data: the PR's final diff from the REST API
        state = "final_only_rest"
        patch.update(diff=pr["diff"], files=pr["files"], diff_truncated=pr["diff_truncated"])
    patch.update(submission_state=state, head_sha=head, base_sha=base,
                 n_commits_at_submission=sum(1 for c in commits if ts(c["committed_at"]) <= created) if commits else None,
                 n_commits_at_t_star=sum(1 for c in commits if ts(c["committed_at"]) <= t) if commits else None,
                 n_commits_final=len(commits) or None)
    return t, patch


def _commit_patch(project: Project, c: dict, use_repo: bool) -> tuple[datetime, dict]:
    t = ts(c["committed_at"])
    patch = {"kind": "commit", "sha": c["sha"], "created_at": iso(t), "submission_state": "exact",
             "text_source": "commit_message",
             "head_sha": c["sha"], "base_sha": (c.get("parents") or [None])[0]}
    if use_repo and repos.has_commit(project, c["sha"]):
        d = repos.commit_diff(project, c["sha"])
        msg = d.pop("message")
        patch.update(d)
    else:
        msg = c.get("message") or c.get("subject") or ""
        patch.update(diff=c.get("diff", ""), files=c.get("files", []), diff_truncated=c.get("diff_truncated", False))
    patch["title"], _, patch["body"] = msg.strip().partition("\n")
    patch["body"] = patch["body"].strip()
    return t, patch


def _patch(project, rec, kind, primary, how, landed, use_repo, sub) -> tuple[datetime | None, dict | None]:
    if kind == "pr":
        t, patch = _pr_patch(project, primary, (sub or {}).get("prs", {}).get(str(primary["number"])), use_repo,
                             landed)
    elif kind == "commit":
        t, patch = _commit_patch(project, primary, use_repo)
    else:
        return None, None
    patch["landed_as"] = how
    return t, patch


def _prior_prs(prs: list[dict], primary: dict | None, t: datetime) -> list[dict]:
    """Other PRs opened before t* (e.g. an earlier attempt), with their state at t*."""
    out = []
    for p in prs:
        if primary is not None and p is primary or ts(p["created_at"]) >= t:
            continue
        out.append({"repo": p["repo"], "number": p["number"], "title": p["title"], "created_at": p["created_at"],
                    "merged_by_t_star": bool(p.get("merged_at") and ts(p["merged_at"]) <= t),
                    "closed_by_t_star": bool(p.get("closed_at") and ts(p["closed_at"]) <= t)})
    return out


def _review_at(project: Project, issue_id: str, patch: dict | None, t_star: datetime) -> dict | None:
    """The fix PR's discussion up to t*: conversation comments, reviews and inline comments."""
    if not patch or patch.get("kind") != "pr":
        return None
    pr = ((load_review(project, issue_id) or {}).get("prs") or {}).get(pr_key(project.github_repo, patch["number"]))
    if not pr or pr.get("missing"):
        return {"fetched": bool(pr), "comments": [], "reviews": [], "review_comments": []}

    def keep(items, field):
        return [x for x in items if x.get(field) and ts(x[field]) <= t_star]
    return {"fetched": True, "comments": keep(pr["comments"], "created_at"),
            "reviews": keep(pr["reviews"], "submitted_at"),
            "review_comments": keep(pr["review_comments"], "created_at")}


CAUSED_LINK_TYPES = ("Regression", "Problem/Incident")   # outward: "breaks", "causes"
_ROSTER: dict = {}   # ROSTER_DIR -> {key: row}


def roster() -> dict[str, dict]:
    """Every Jira issue's roster row by key: data/raw_roster/*.jsonl (`roster` command)."""
    d = config.ROSTER_DIR
    if d not in _ROSTER:
        rows = {}
        for f in sorted(d.glob("*.jsonl")):
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    rows[row["key"]] = row
        _ROSTER[d] = rows
    return _ROSTER[d]


def caused_links(issue: dict) -> list[tuple[str, str]]:
    """(link type, key) of every issue this one is linked as breaking or causing."""
    return [(L["type"], L["outward"]) for L in issue.get("issuelinks") or []
            if L.get("type") in CAUSED_LINK_TYPES and L.get("outward")]


def caused_later(issue: dict, after: datetime, known: dict[str, dict]) -> list[dict]:
    """The bugs filed after `after` that Jira links as broken by or caused by this issue.

    Only linked issues of type Bug count (a Regression link to an Improvement such as
    "Add .flattened-pom.xml to .gitignore" is housekeeping, not a failure). `known` maps a
    key to its roster row (issuetype, created); a linked issue missing from it is skipped
    with a warning (run `roster` to fetch it).
    """
    out = []
    for kind, key in caused_links(issue):
        row = known.get(key)
        if row is None:
            log.warning("%s: linked issue %s is not in the roster; run `python -m reopen_data roster`",
                        issue.get("key"), key)
            continue
        created = ts(row.get("created"))
        if row.get("issuetype") == "Bug" and created and created > after:
            out.append({"key": key, "link": kind, "created": iso(created)})
    return out


REVERT_LABELS = Path(__file__).resolve().parent / "labels" / "spark_reverts.csv"
REVERT_EXCLUDE = {"environment": "reopen_environment", "revert_undone": "reopen_revert_undone"}
DIRECT_PUSH_EXCLUDE = "direct_push"   # Jira fixes pushed without a PR (team decision, Dec 20 2026)
EXCLUDE_JIRA_DIRECT_PUSH = True       # the labelling tests turn it off to label direct pushes
POST_SPLIT_EXCLUDE = (*REVERT_EXCLUDE.values(), DIRECT_PUSH_EXCLUDE)   # excluded after the split: boundaries stay put
_REVERTS: dict = {}


def revert_exclusion(key: str) -> str:
    """The exclusion reason for a reverted fix classified in spark_reverts.csv, or ''."""
    if not _REVERTS:
        with open(REVERT_LABELS, encoding="utf-8", newline="") as f:
            _REVERTS.update({r["key"]: REVERT_EXCLUDE.get(r["revert_class"], "") for r in csv.DictReader(f)})
    return _REVERTS.get(key, "")


def _first_real_reopen(counted: list[dict]) -> datetime | None:
    return min((r["time"] for r in counted if not r["admin_hints"]), default=None)


def _exclusion(fix_source, kind, counted, t_star, github_ready) -> str | None:
    if not github_ready:
        return "github_not_fetched"
    if kind is None or fix_source in (None, "closure_fallback", "resolutiondate_fallback"):
        return "no_patch"
    if any(r["time"] <= t_star for r in counted):
        return "reopen_before_t_star"
    return None


# ======================================================================= Jira
def jira_status_events(issue: dict) -> tuple[list[dict], list[dict]]:
    closures, reopens, res_changes = [], [], []
    resolution = None
    for h in sorted(issue["changelog"], key=lambda h: h["created"]):
        t = ts(h["created"])
        prior_res = resolution
        status_item = None
        for it in h["items"]:
            if it["field"] == "resolution":
                resolution = it["to"]
                res_changes.append((t, it["to"]))
            elif it["field"] == "status":
                status_item = it
        if not status_item:
            continue
        frm_closed = status_item["from"] in config.JIRA_CLOSED_STATUSES
        to_closed = status_item["to"] in config.JIRA_CLOSED_STATUSES
        if frm_closed and not to_closed:
            reopens.append({"time": t, "author": h.get("author"), "from": status_item["from"],
                            "to": status_item["to"], "prior_resolution": prior_res})
        elif to_closed and not frm_closed:
            closures.append({"time": t, "status": status_item["to"], "resolution": resolution})
    for c in closures:  # resolution sometimes lands in a separate, slightly later history entry
        if c["resolution"] is None:
            c["resolution"] = next((r for (rt, r) in res_changes
                                    if r and c["time"] <= rt <= c["time"] + timedelta(minutes=5)), None)
    return closures, reopens


def jira_field_at(issue: dict, field: str, cutoff: datetime, current):
    """Single-valued field as it was at `cutoff` (first later change's 'from')."""
    for h in sorted(issue["changelog"], key=lambda h: h["created"]):
        if ts(h["created"]) > cutoff:
            for it in h["items"]:
                if it["field"] == field:
                    return it["from"]
    return current


def jira_multi_at(issue: dict, field: str, cutoff: datetime, current: list[str]) -> list[str]:
    """Multi-valued field (Component, Version) rolled back to `cutoff`."""
    values = list(current)
    for h in sorted(issue["changelog"], key=lambda h: h["created"], reverse=True):
        if ts(h["created"]) <= cutoff:
            break
        for it in h["items"]:
            if it["field"] == field:
                if it["to"] in values:
                    values.remove(it["to"])
                if it["from"] and it["from"] not in values:
                    values.append(it["from"])
    return values


def build_jira(project: Project, rec: dict, use_repo: bool) -> dict:
    issue = rec["issue"]
    closures, reopens = jira_status_events(issue)
    prs = [p for p in rec.get("prs", []) if not p.get("missing")]

    # ---- fix time candidates (label side; unchanged by the choice of t*)
    cands: list[tuple[datetime, str]] = []
    commits = repos.find_commits(project, issue["key"]) if use_repo else []
    # A "fix" from long before the issue was filed is an old PR/commit mentioned in the
    # discussion (often as the cause), not the fix.
    earliest = ts(issue["created"]) - FIX_BEFORE_ISSUE_SLACK
    commits = [c for c in commits if ts(c["committed_at"]) >= earliest]
    for c in commits:
        cands.append((ts(c["committed_at"]), "commit"))
    resolved_by = {r["number"] for r in rec.get("pr_refs", []) if "resolved_by_comment" in r["sources"]}
    prs = [p for p in prs if not p.get("closed_at") or ts(p["closed_at"]) >= earliest]
    for p in prs:
        if p.get("merged_at"):
            cands.append((ts(p["merged_at"]), "pr_merged"))
        elif p.get("closed_at") and p["number"] in resolved_by:  # Spark merge script closes, not merges
            cands.append((ts(p["closed_at"]), "pr_closed_resolved_by"))
    if not prs:  # GitHub not fetched: Spark's "Issue resolved by pull request N" comment marks the merge
        cands += [(ts(r["first_seen"]), "resolved_by_comment") for r in rec.get("pr_refs", [])
                  if "resolved_by_comment" in r["sources"] and r["first_seen"]]
    fixed_closures = [c for c in closures if _is_fix(c["resolution"])]
    if cands:
        fix_time, fix_source = min(cands)
    elif fixed_closures:
        fix_time, fix_source = fixed_closures[0]["time"], "closure_fallback"
    else:
        fix_time, fix_source = ts(issue.get("resolutiondate")), "resolutiondate_fallback"

    closure_time = _closure_after(fixed_closures, reopens, fix_time)
    if closure_time is None and _is_fix(issue.get("resolution")):
        closure_time = ts(issue.get("resolutiondate"))

    counted = [r for r in reopens if fix_time and r["time"] > fix_time and _is_fix(r["prior_resolution"])]
    classify_reopens(counted, closures, [{"time": ts(c["created"]), "author": c["author"], "body": c["body"]}
                                         for c in issue["comments"]],
                     repeated=lambda when: same_patch_again(project, commits, when))

    # ---- t*: acceptance of the primary fix
    repo = project.github_repo.lower()
    same_repo = [p for p in prs if p["repo"].lower() == repo]
    fix_prs = []
    for p in same_repo:
        at = p.get("merged_at") or (p.get("closed_at") if p["number"] in resolved_by else None)
        if at:
            fix_prs.append({**p, "_fix_at": ts(at)})
    sub = load_sub(project, rec["issue_id"])
    kind, primary, how, landed_at = _primary_fix(fix_prs, commits, same_repo, sub)
    # Without the GitHub data a PR-based fix would be mistaken for a commit-only one.
    github_ready = rec.get("github_done", False) or not any(r["repo"].lower() == repo for r in rec.get("pr_refs", []))
    t_patch, patch = _patch(project, rec, kind, primary, how, landed_at, use_repo, sub) if github_ready else (None, None)
    t_star = max(t_patch, ts(issue["created"])) if t_patch else None
    exclude = _exclusion(fix_source, kind, counted, t_star, github_ready)
    first = _first_real_reopen(counted)
    landed = [(p, ts(p.get("merged_at") or p["closed_at"])) for p in prs
              if p.get("merged_at") or (p.get("closed_at") and p["number"] in resolved_by)]
    links = [ts(c["created"]) for c in issue["changelog"] for i in c["items"] if i["field"] == "Link" and i.get("to")]
    said = [{"time": ts(c["created"]), "author": c["author"], "body": c["body"]} for c in issue["comments"]]
    caused = caused_later(issue, max(t_star, fix_time), roster()) if t_star and fix_time else []
    if (not exclude and use_repo and first and not caused
            and not confirmed(project, fix_time, first, commits, landed, (), links, said)):
        exclude = "reopen_unconfirmed"
    if other_branch_only(counted, (patch or {}).get("base_ref")) and not exclude:
        exclude = "reopen_other_branch"
    if not exclude and first and not caused and revert_exclusion(issue["key"]):
        exclude = revert_exclusion(issue["key"])
    if not exclude and kind == "commit" and EXCLUDE_JIRA_DIRECT_PUSH:
        exclude = DIRECT_PUSH_EXCLUDE

    inputs = None
    if not exclude:
        prim = next((p for p in prs if kind == "pr" and p["number"] == primary["number"]
                     and p["repo"] == primary["repo"]), None)
        inputs = {
            "summary": jira_field_at(issue, "summary", t_star, issue["summary"]),
            "description": jira_field_at(issue, "description", t_star, issue["description"]) or "",
            "priority": jira_field_at(issue, "priority", t_star, issue["priority"]),
            "issuetype": jira_field_at(issue, "issuetype", t_star, issue["issuetype"]),
            "labels": (jira_field_at(issue, "labels", t_star, " ".join(issue["labels"])) or "").split(),
            "components": jira_multi_at(issue, "Component", t_star, issue["components"]),
            "affects_versions": jira_multi_at(issue, "Version", t_star, issue["versions"]),
            "created": issue["created"], "reporter": issue["reporter"],
            "comments": [c for c in issue["comments"] if ts(c["created"]) <= t_star],
            "patch": patch,
            "review": _review_at(project, rec["issue_id"], patch, t_star),
            "prior_prs": _prior_prs(prs, prim, t_star),
            "repo_snapshot": {"repo": project.github_repo, "base_sha": patch["base_sha"],
                              "head_sha": patch["head_sha"]},
        }

    return _record(project, rec, issue["key"], issue["html_url"], fix_time, fix_source, closure_time,
                   reopens, counted, inputs, t_star, kind, patch, exclude,
                   flags={"has_linked_pr": bool(rec.get("pr_refs")), "github_fetched": rec.get("github_done", False),
                          "repo_used": use_repo, "current_status": issue["status"]}, caused=caused)


# ======================================================================= GitHub (VS Code)
def github_status_events(issue: dict) -> tuple[list[dict], list[dict]]:
    labels: set[str] = set()
    closures, reopens, label_adds = [], [], []
    for e in issue["timeline"]:
        t = ts(e.get("created_at"))
        if e["event"] == "labeled":
            labels.add(e["label"])
            label_adds.append((t, e["label"]))
        elif e["event"] == "unlabeled":
            labels.discard(e["label"])
        elif e["event"] == "closed":
            if closures and closures[-1]["time"] == t:  # GitHub emits duplicate close events
                closures[-1]["commit_id"] = closures[-1]["commit_id"] or e.get("commit_id")
                continue
            closures.append({"time": t, "commit_id": e.get("commit_id"), "state_reason": e.get("state_reason"),
                             "labels": set(labels)})
        elif e["event"] == "reopened":
            reopens.append({"time": t, "author": e.get("actor"), "prior_closure": closures[-1] if closures else None})
    for i, c in enumerate(closures):
        nxt = next((r["time"] for r in reopens if r["time"] > c["time"]), None)
        end = min(x for x in (c["time"] + LABEL_SETTLE, nxt) if x)
        c["labels"] |= {l for (lt, l) in label_adds if c["time"] <= lt <= end}
        c["fix_like"] = (c["state_reason"] in (None, "completed") and
                         not any(l.startswith("*") or l.lower() in GH_NON_FIX_LABELS for l in c["labels"]))
        c["labels"] = sorted(c["labels"])
    return closures, reopens


def github_field_at(issue: dict, cutoff: datetime) -> tuple[str, list[str]]:
    title = issue["title"]
    for e in issue["timeline"]:
        if e["event"] == "renamed" and ts(e["created_at"]) > cutoff:
            title = e["rename"]["from"]
            break
    labels: set[str] = set()
    for e in issue["timeline"]:
        if ts(e.get("created_at")) and ts(e["created_at"]) > cutoff:
            break
        if e["event"] == "labeled":
            labels.add(e["label"])
        elif e["event"] == "unlabeled":
            labels.discard(e["label"])
    return title, sorted(labels)


def build_github(project: Project, rec: dict, use_repo: bool) -> dict:
    issue = rec["issue"]
    number = issue["number"]
    closures, reopens = github_status_events(issue)
    kw = _closing_kw(project.github_repo, number)
    earliest = ts(issue["created_at"]) - FIX_BEFORE_ISSUE_SLACK  # see build_jira
    prs = [p for p in rec.get("prs", []) if not p.get("missing")
           and (not p.get("closed_at") or ts(p["closed_at"]) >= earliest)]
    commits = [c for c in rec.get("commits", []) if not c.get("missing") and ts(c["committed_at"]) >= earliest]
    closing_shas = {c["commit_id"] for c in closures if c["commit_id"]}

    cands: list[tuple[datetime, str]] = []
    fix_commits = [c for c in commits if c["sha"] in closing_shas or c.get("closing") or kw.search(c["message"])]
    cands += [(ts(c["committed_at"]), "commit") for c in fix_commits]
    fix_prs = [p for p in prs if p.get("merged_at") and
               (p.get("merge_commit_sha") in closing_shas or kw.search(f"{p['title']}\n{p['body']}"))]
    cands += [(ts(p["merged_at"]), "pr_merged") for p in fix_prs]
    fix_closures = [c for c in closures if c["fix_like"]]
    if cands:
        fix_time, fix_source = min(cands)
    elif fix_closures:
        fix_time, fix_source = fix_closures[0]["time"], "closure_fallback"
    else:
        fix_time, fix_source = None, None

    closure_time = _closure_after(fix_closures, reopens, fix_time)
    counted = [r for r in reopens if fix_time and r["time"] > fix_time
               and r["prior_closure"] and r["prior_closure"]["fix_like"]]
    classify_reopens(counted, closures, [{"time": ts(e["created_at"]), "author": e["actor"], "body": e.get("body", "")}
                                         for e in issue["timeline"] if e["event"] == "commented"])

    # ---- t*: acceptance of the primary fix
    sub = load_sub(project, rec["issue_id"])
    kind, primary, how, landed_at = _primary_fix([{**p, "_fix_at": ts(p["merged_at"])} for p in fix_prs],
                                                 fix_commits, prs, sub)
    github_ready = rec.get("github_done", False) or not (rec.get("pr_refs") or rec.get("commit_refs"))
    t_patch, patch = _patch(project, rec, kind, primary, how, landed_at, use_repo, sub) if github_ready else (None, None)
    t_star = max(t_patch, ts(issue["created_at"])) if t_patch else None
    exclude = _exclusion(fix_source, kind, counted, t_star, github_ready)
    first = _first_real_reopen(counted)
    own = f"/repos/{project.github_repo.lower()}/"
    referenced = [(ts(e["created_at"]), e["commit_id"]) for e in issue["timeline"] if e["event"] == "referenced"
                  and e.get("commit_id") and own in (e.get("commit_url") or "").lower()]
    landed = [(p, ts(p["merged_at"])) for p in prs if p.get("merged_at")]
    known = {p["number"] for p in prs}
    for e in issue["timeline"]:     # merged PRs of other repositories
        src = e.get("source") or {}
        if e["event"] == "cross-referenced" and src.get("is_pr") and src.get("merged_at") and src["number"] not in known:
            landed.append(({}, ts(src["merged_at"])))
    follow_ups = [ts(e["created_at"]) for e in issue["timeline"] if e["event"] == "cross-referenced"
                  and not (e.get("source") or {}).get("is_pr")]
    said = [{"time": ts(e["created_at"]), "author": e["actor"], "body": e.get("body", "")}
            for e in issue["timeline"] if e["event"] == "commented"]
    if not exclude and first and not confirmed(project, fix_time, first, commits, landed, referenced, follow_ups, said):
        exclude = "reopen_unconfirmed"
    if other_branch_only(counted, (patch or {}).get("base_ref")) and not exclude:
        exclude = "reopen_other_branch"

    inputs = None
    body_hist = (sub or {}).get("issue_body")
    if not exclude:
        title, labels = github_field_at(issue, t_star)
        if body_hist and not body_hist.get("missing"):
            description = _version_at(body_hist["versions"], t_star, issue["body"])
            desc_source = "as_of_t_star" if not body_hist.get("truncated") else "edit_history_truncated"
        else:
            description, desc_source = issue["body"], "current_may_be_edited"
        prim = next((p for p in prs if kind == "pr" and p["number"] == primary["number"]), None)
        inputs = {
            "summary": title, "description": description, "description_source": desc_source, "labels": labels,
            "created": issue["created_at"], "reporter": issue["author"],
            "comments": [{"author": e["actor"], "created": e["created_at"], "body": e.get("body", "")}
                         for e in issue["timeline"] if e["event"] == "commented" and ts(e["created_at"]) <= t_star],
            "patch": patch,
            "review": _review_at(project, rec["issue_id"], patch, t_star),
            "prior_prs": _prior_prs(prs, prim, t_star),
            "repo_snapshot": {"repo": project.github_repo, "base_sha": patch["base_sha"],
                              "head_sha": patch["head_sha"]},
        }

    return _record(project, rec, f"#{number}", issue["html_url"], fix_time, fix_source, closure_time,
                   reopens, counted, inputs, t_star, kind, patch, exclude,
                   flags={"has_linked_pr": bool(rec.get("pr_refs")), "has_linked_commit": bool(rec.get("commit_refs")),
                          "github_fetched": rec.get("github_done", False), "repo_used": use_repo,
                          "current_state": issue["state"]})


# ======================================================================= shared
def _closure_after(fixed_closures: list[dict], reopens: list[dict], fix_time: datetime | None) -> datetime | None:
    """The closure that follows the fix (label-side bookkeeping; not the cutoff).

    A fixed closure shortly before the fix counts only if the issue stayed closed
    until the fix landed (Jira is often resolved moments before the commit
    timestamp). A premature close that was reopened before the fix is skipped
    in favour of the first fixed closure after the fix.
    """
    if not fixed_closures:
        return None
    if not fix_time:
        return fixed_closures[0]["time"]
    before = [c for c in fixed_closures if fix_time - FIX_BEFORE_CLOSE_SLACK <= c["time"] < fix_time]
    if before and not any(before[-1]["time"] < r["time"] <= fix_time for r in reopens):
        return before[-1]["time"]
    after = [c for c in fixed_closures if c["time"] >= fix_time]
    return (after or fixed_closures)[0]["time"]


def _record(project, rec, key, url, fix_time, fix_source, closure_time, reopens, counted, inputs,
            t_star, kind, patch, exclude, flags, caused=()) -> dict:
    real = [r for r in counted if not r["admin_hints"]]
    return {
        "project": project.name, "issue_id": rec["issue_id"], "key": key, "url": url,
        "label": {
            # Main target: a post-fix reopen not explained as backport/metadata/quick re-close,
            # or a later bug that Jira links as caused by this fix.
            "reopened": bool(real) or bool(caused), "n_reopens_after_fix": len(real),
            "reopened_status": bool(real),
            # Post-t* information: for auditing labels only, never a model input.
            "caused_later": list(caused),
            # CLAUDE.md rule taken literally (includes administrative reopens).
            "reopened_incl_admin": bool(counted), "n_reopens_incl_admin": len(counted),
            "n_reopens_total": len(reopens),
            "fix_time": iso(fix_time), "fix_source": fix_source, "closure_time": iso(closure_time),
            # Post-t* information: for auditing labels only, never a model input.
            "reopens": [{"time": iso(r["time"]), "author": r.get("author"), "admin_hints": r["admin_hints"],
                         "other_branch": r.get("other_branch", False), "context": r["context"]} for r in counted],
        },
        "t_star": iso(t_star),
        "fix_kind": kind,
        "submission_state": (patch or {}).get("submission_state"),
        "exclude_reason": exclude,
        "flags": flags,
        "inputs": inputs,
    }


CSV_COLUMNS = ["issue_id", "key", "reopened", "n_reopens_after_fix", "reopened_incl_admin", "n_reopens_total",
               "fix_source", "fix_time", "closure_time", "t_star", "fix_kind", "submission_state", "primary_pr",
               "base_sha", "head_sha", "github_fetched", "exclude_reason", "n_caused_later"]


def csv_row(ex: dict) -> list:
    lab, patch = ex["label"], (ex["inputs"] or {}).get("patch") or {}
    return [ex["issue_id"], ex["key"], int(lab["reopened"]), lab["n_reopens_after_fix"],
            int(lab["reopened_incl_admin"]), lab["n_reopens_total"], lab["fix_source"], lab["fix_time"],
            lab["closure_time"], ex["t_star"], ex["fix_kind"], ex["submission_state"],
            patch.get("number"), patch.get("base_sha"), patch.get("head_sha"),
            int(ex["flags"]["github_fetched"]), ex["exclude_reason"], len(lab.get("caused_later") or ())]


def build_project(project: Project, issue_ids: list[str] | None = None, use_repo: bool | None = None) -> dict:
    raw_dir = config.RAW_DIR / project.name
    ids = issue_ids or sorted(p.stem for p in raw_dir.glob("*.json"))
    if use_repo is None:
        use_repo = repos.has_repo(project)
        if not use_repo:
            log.warning("%s: no local clone at %s; fix commits/diffs from git are skipped "
                        "(run `clone` first for better labels)", project.name, repos.repo_path(project))
    elif not use_repo:
        log.info("%s: provisional build without the local clone", project.name)
    builder = build_jira if project.tracker == "jira" else build_github
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = config.PROCESSED_DIR / f"{project.name}.jsonl"
    out_csv = config.PROCESSED_DIR / f"{project.name}_labels.csv"
    stats = {"built": 0, "skipped": 0, "usable": 0, "usable_positives": 0, "excluded": {}, "submission_state": {}}
    with open(out_jsonl, "w", encoding="utf-8") as fj, open(out_csv, "w", newline="", encoding="utf-8") as fc:
        w = csv.writer(fc)
        w.writerow(CSV_COLUMNS)
        for i in ids:
            rec = load_raw(project, i)
            if not rec or rec.get("missing") or "issue" not in rec:
                stats["skipped"] += 1
                continue
            try:
                ex = builder(project, rec, use_repo)
            except Exception as e:
                log.error("%s %s: %s: %s", project.name, i, type(e).__name__, e)
                stats["skipped"] += 1
                continue
            fj.write(json.dumps(ex, ensure_ascii=False) + "\n")
            lab = ex["label"]
            w.writerow(csv_row(ex))
            stats["built"] += 1
            if ex["exclude_reason"]:
                stats["excluded"][ex["exclude_reason"]] = stats["excluded"].get(ex["exclude_reason"], 0) + 1
            else:
                stats["usable"] += 1
                stats["usable_positives"] += lab["reopened"]
                s = ex["submission_state"]
                stats["submission_state"][s] = stats["submission_state"].get(s, 0) + 1
    stats["output"] = str(out_jsonl)
    return stats
