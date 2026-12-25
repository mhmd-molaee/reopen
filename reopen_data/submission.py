"""Submission-time (t*) data: what each fix PR looked like when it was opened.

t* is when the fix was submitted: the PR's creation time (for a fix pushed
straight to a branch, the commit time). The REST data in data/raw/ only has
each PR's final state, so this stage adds, via GitHub GraphQL (its own 5,000
points/hour budget, separate from REST):
  * per fix PR: creation time, pushed commits with committer and author
    dates, force-pushes, title renames, draft/ready events, and the full edit
    history of the description;
  * per VS Code issue: the edit history of the issue description;
and fetches refs/pull/<n>/head into the local clone so `build` can compute
the diff as submitted with git. Output: data/raw_submission/<project>/<id>.json,
kept apart from data/raw/ because the main fetch writes those concurrently.
"""
from __future__ import annotations

import json
import logging
import os
import threading

from . import config, repos
from .client import HttpClient
from .config import Project
from .fetch import load_raw

log = logging.getLogger(__name__)

PR_BATCH = 20
ISSUE_BATCH = 50

_TIMELINE = """timelineItems(first: 100__AFTER__, itemTypes: [PULL_REQUEST_COMMIT, HEAD_REF_FORCE_PUSHED_EVENT,
      RENAMED_TITLE_EVENT, READY_FOR_REVIEW_EVENT, CONVERT_TO_DRAFT_EVENT]) {
    pageInfo { hasNextPage endCursor }
    nodes { __typename
      ... on PullRequestCommit { commit { oid committedDate authoredDate } }
      ... on HeadRefForcePushedEvent { createdAt beforeCommit { oid } afterCommit { oid } }
      ... on RenamedTitleEvent { createdAt previousTitle currentTitle }
      ... on ReadyForReviewEvent { createdAt }
      ... on ConvertToDraftEvent { createdAt } } }"""
# The oldest edit is the original text (its editedAt equals the creation time).
_EDITS = "userContentEdits(first: 100) { totalCount nodes { editedAt diff } }"
PR_FRAGMENT = ("fragment P on PullRequest { number createdAt title body isDraft baseRefName baseRefOid "
               "headRefOid mergedAt closedAt " + _EDITS + " " + _TIMELINE.replace("__AFTER__", "") + " }")
ISSUE_FRAGMENT = "fragment I on Issue { number createdAt body " + _EDITS + " }"


# ------------------------------------------------------------------ storage
def sub_path(project: Project, issue_id: str):
    return config.SUBMISSION_DIR / project.name / f"{issue_id}.json"


def load_sub(project: Project, issue_id: str) -> dict | None:
    p = sub_path(project, issue_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_sub(project: Project, issue_id: str, rec: dict) -> None:
    p = sub_path(project, issue_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _absent_path(project: Project):
    return config.SUBMISSION_DIR / project.name / "_absent_pr_refs.json"


# ------------------------------------------------------------------ GraphQL
def _edits(conn: dict) -> tuple[list[dict], bool]:
    nodes = [n for n in conn["nodes"] if n and n.get("diff") is not None]
    versions = sorted(({"edited_at": n["editedAt"], "body": n["diff"]} for n in nodes), key=lambda v: v["edited_at"])
    return versions, conn["totalCount"] > len(conn["nodes"])


def _add_timeline(nodes: list[dict], out: dict) -> None:
    for n in nodes:
        t = n.get("__typename")
        if t == "PullRequestCommit":
            c = n["commit"]
            out["commits"].append({"oid": c["oid"], "committed_at": c["committedDate"], "authored_at": c["authoredDate"]})
        elif t == "HeadRefForcePushedEvent":
            out["force_pushes"].append({"at": n["createdAt"], "before": (n.get("beforeCommit") or {}).get("oid"),
                                        "after": (n.get("afterCommit") or {}).get("oid")})
        elif t == "RenamedTitleEvent":
            out["renames"].append({"at": n["createdAt"], "from": n["previousTitle"], "to": n["currentTitle"]})
        elif t == "ReadyForReviewEvent":
            out["ready_for_review"].append(n["createdAt"])
        elif t == "ConvertToDraftEvent":
            out["converted_to_draft"].append(n["createdAt"])


def _more_timeline(client: HttpClient, repo: str, number: int, cursor: str) -> dict:
    owner, name = repo.split("/")
    q = ("query($o: String!, $n: String!, $num: Int!) { repository(owner: $o, name: $n) { pullRequest(number: $num) { "
         + _TIMELINE.replace("__AFTER__", ", after: " + json.dumps(cursor)) + " } } }")
    j = client.graphql(q, {"o": owner, "n": name, "num": number})
    return j["data"]["repository"]["pullRequest"]["timelineItems"]


def _norm_pr(client: HttpClient, repo: str, node: dict) -> dict:
    out = {"number": node["number"], "created_at": node["createdAt"], "title": node["title"],
           "body": node["body"] or "", "is_draft_now": node["isDraft"], "base_ref": node["baseRefName"],
           "base_oid": node["baseRefOid"], "head_oid": node["headRefOid"], "merged_at": node["mergedAt"],
           "closed_at": node["closedAt"], "commits": [], "force_pushes": [], "renames": [],
           "ready_for_review": [], "converted_to_draft": []}
    out["body_versions"], out["body_edits_truncated"] = _edits(node["userContentEdits"])
    tl = node["timelineItems"]
    _add_timeline(tl["nodes"], out)
    for _ in range(20):
        if not tl["pageInfo"]["hasNextPage"]:
            break
        tl = _more_timeline(client, repo, node["number"], tl["pageInfo"]["endCursor"])
        _add_timeline(tl["nodes"], out)
    out["timeline_truncated"] = tl["pageInfo"]["hasNextPage"]
    out["title_at_creation"] = out["renames"][0]["from"] if out["renames"] else out["title"]
    return out


def _batched(client: HttpClient, repo: str, numbers: list[int], kind: str) -> dict[int, dict]:
    """{number: normalised node or {"missing": True}}. Numbers that failed for
    other reasons are left out, so the next pass retries them."""
    owner, name = repo.split("/")
    field, frag, size = (("pullRequest", PR_FRAGMENT, PR_BATCH) if kind == "pr" else ("issue", ISSUE_FRAGMENT, ISSUE_BATCH))
    spread = "...P" if kind == "pr" else "...I"
    out: dict[int, dict] = {}
    for i in range(0, len(numbers), size):
        part = numbers[i:i + size]
        q = ("query { repository(owner: %s, name: %s) { %s } }\n%s" % (
            json.dumps(owner), json.dumps(name),
            " ".join(f"n{n}: {field}(number: {n}) {{ {spread} }}" for n in part), frag))
        j = client.graphql(q)
        data = (j.get("data") or {}).get("repository") or {}
        not_found = {e["path"][1] for e in j.get("errors") or []
                     if e.get("type") == "NOT_FOUND" and len(e.get("path") or []) >= 2}
        other = [e for e in j.get("errors") or [] if e.get("type") != "NOT_FOUND"]
        if other:
            log.warning("%s GraphQL errors (%s batch): %s", repo, kind, str(other[:2])[:300])
        for n in part:
            node = data.get(f"n{n}")
            if node:
                out[n] = _norm_pr(client, repo, node) if kind == "pr" else {
                    "created_at": node["createdAt"], "body": node["body"] or "",
                    **dict(zip(("versions", "truncated"), _edits(node["userContentEdits"])))}
            elif f"n{n}" in not_found:
                out[n] = {"missing": True}
    return out


# ------------------------------------------------------------------ driver
def wanted_prs(project: Project, rec: dict) -> list[int]:
    """Same-repo PRs fetched for the issue (the fix PR is among them)."""
    if not rec.get("github_done"):
        return []
    repo = project.github_repo.lower()
    return sorted({p["number"] for p in rec.get("prs", []) if not p.get("missing") and p["repo"].lower() == repo})


def run_project(project: Project, client: HttpClient, complete: set[str] | None = None,
                issue_ids: list[str] | None = None) -> dict:
    """One pass: fetch whatever submission data is missing for issues whose REST
    data is ready, then fetch their PR heads with git. `complete` caches issue
    ids already finished, so repeated passes don't re-read them."""
    complete = complete if complete is not None else set()
    ids = issue_ids or sorted(p.stem for p in (config.RAW_DIR / project.name).glob("*.json"))
    subs: dict[str, dict] = {}
    need_pr: dict[int, list[str]] = {}
    need_issue: list[str] = []
    for i in ids:
        if i in complete:
            continue
        rec = load_raw(project, i)
        if not rec or rec.get("missing") or "issue" not in rec:
            complete.add(i)
            continue
        sub = load_sub(project, i) or {"issue_id": i, "prs": {}}
        todo = [n for n in wanted_prs(project, rec) if str(n) not in sub["prs"]]
        body = project.tracker == "github" and "issue_body" not in sub
        if not todo and not body:
            if rec.get("github_done"):
                complete.add(i)  # REST enrichment is final, so this issue needs nothing more
            continue
        subs[i] = sub
        for n in todo:
            need_pr.setdefault(n, []).append(i)
        if body:
            need_issue.append(i)

    stats = {"issues": len(subs), "prs": len(need_pr), "issue_bodies": len(need_issue)}
    nums = sorted(need_pr)
    for k in range(0, len(nums), PR_BATCH * 10):  # save every 10 batches
        got = _batched(client, project.github_repo, nums[k:k + PR_BATCH * 10], "pr")
        touched = set()
        for n, d in got.items():
            for i in need_pr[n]:
                subs[i]["prs"][str(n)] = d
                touched.add(i)
        for i in touched:
            save_sub(project, i, subs[i])
    for k in range(0, len(need_issue), ISSUE_BATCH * 10):
        part = need_issue[k:k + ISSUE_BATCH * 10]
        got = _batched(client, project.github_repo, [int(i) for i in part], "issue")
        for i in part:
            if int(i) in got:
                subs[i]["issue_body"] = got[int(i)]
                save_sub(project, i, subs[i])

    if repos.has_repo(project):
        stats["git"] = fetch_heads(project)
    stats["graphql_calls"] = client.gql_calls
    return stats


def fetch_heads(project: Project) -> int:
    """git-fetch refs/pull/<n>/head for every PR in the submission records."""
    absent_file = _absent_path(project)
    absent = set(json.loads(absent_file.read_text())) if absent_file.exists() else set()
    numbers = set()
    for f in (config.SUBMISSION_DIR / project.name).glob("*.json"):
        if f.name.startswith("_"):
            continue
        sub = json.loads(f.read_text(encoding="utf-8"))
        numbers |= {int(n) for n, d in sub["prs"].items() if not d.get("missing")}
    todo = sorted(numbers - absent)
    newly_absent = repos.fetch_pr_heads(project, todo)
    if newly_absent:
        absent |= set(newly_absent)
        absent_file.write_text(json.dumps(sorted(absent)))
    return len(todo)
