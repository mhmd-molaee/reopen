"""Review discussion of each fix PR, for t* at the merge.

With t* moved from the PR's submission to its merge, everything said on the
fix PR before it landed is a model input: the conversation comments, the
reviews (approve / request changes / comment, with their text) and the inline
review comments anchored to code. This stage fetches them for the fix PR of
every instance in data/processed/<project>_labels.csv (fix_kind "pr").

GitHub GraphQL does it in batches (its own 5,000 points/hour budget, apart from
REST). A PR with more than one query holds (more than 100 comments, 30 reviews,
or 30 inline comments in one review) is fetched again over REST, which pages
through all of it; so is a PR whose batch keeps failing.

Output: data/raw_review/<project>/<issue_id>.json =
  {"issue_id", "prs": {"<owner/repo>#<n>": {comments, reviews, review_comments, ...}}}
Everything is kept with its time; `build` decides what falls before t*.
Bot accounts are kept too: GraphQL gives a bot's login without the "[bot]"
suffix that REST and bots.is_bot use, so it is added back here.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import threading

import requests

from . import config
from .client import HttpClient
from .config import Project
from .github import _comment, _login

log = logging.getLogger(__name__)

BATCH = 10           # PRs per query; CI bots post long comments, so responses get big
COMMENTS = 100
REVIEWS = 30
REVIEW_COMMENTS = 30

_AUTHOR = "author { __typename login }"
FRAGMENT = (
    "fragment D on PullRequest { number createdAt mergedAt closedAt "
    f"comments(first: {COMMENTS}) {{ totalCount nodes {{ {_AUTHOR} createdAt body }} }} "
    f"reviews(first: {REVIEWS}) {{ totalCount nodes {{ {_AUTHOR} state submittedAt body "
    f"comments(first: {REVIEW_COMMENTS}) {{ totalCount nodes {{ databaseId {_AUTHOR} createdAt body path line "
    "originalLine diffHunk outdated replyTo { databaseId } } } } } }")


# ------------------------------------------------------------------ storage
def review_dir(project: Project):
    return config.DATA_DIR / "raw_review" / project.name


def load_review(project: Project, issue_id: str) -> dict | None:
    p = review_dir(project) / f"{issue_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_review(project: Project, issue_id: str, rec: dict) -> None:
    p = review_dir(project) / f"{issue_id}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def pr_key(repo: str, number: int) -> str:
    return f"{repo}#{number}"


# ------------------------------------------------------------------ GraphQL
def _author(node: dict) -> str | None:
    a = node.get("author")
    if not a:
        return None  # deleted account ("ghost")
    return a["login"] + "[bot]" if a.get("__typename") == "Bot" and not a["login"].endswith("[bot]") else a["login"]


def _norm(repo: str, node: dict) -> tuple[dict, bool]:
    """(record, complete): complete is False when a connection had more items than fetched."""
    comments, reviews = node["comments"], node["reviews"]
    complete = comments["totalCount"] <= len(comments["nodes"]) and reviews["totalCount"] <= len(reviews["nodes"])
    out = {"repo": repo, "number": node["number"], "created_at": node["createdAt"],
           "merged_at": node["mergedAt"], "closed_at": node["closedAt"], "source": "graphql",
           "comments": [{"author": _author(c), "created_at": c["createdAt"], "body": c["body"] or ""}
                        for c in comments["nodes"]],
           "reviews": [], "review_comments": []}
    for r in reviews["nodes"]:
        out["reviews"].append({"author": _author(r), "state": r["state"], "submitted_at": r["submittedAt"],
                               "body": r["body"] or ""})
        rc = r["comments"]
        complete &= rc["totalCount"] <= len(rc["nodes"])
        for c in rc["nodes"]:
            out["review_comments"].append({
                "id": c["databaseId"], "author": _author(c), "created_at": c["createdAt"], "body": c["body"] or "",
                "path": c["path"], "line": c["line"] or c["originalLine"], "diff_hunk": c["diffHunk"],
                "outdated": c["outdated"], "in_reply_to": (c.get("replyTo") or {}).get("databaseId")})
    out["review_comments"].sort(key=lambda c: c["created_at"] or "")
    return out, complete


def _query(client: HttpClient, repo: str, numbers: list[int]) -> dict:
    owner, name = repo.split("/")
    q = ("query { repository(owner: %s, name: %s) { %s } }\n%s" % (
        json.dumps(owner), json.dumps(name),
        " ".join(f"n{n}: pullRequest(number: {n}) {{ ...D }}" for n in numbers), FRAGMENT))
    return client.graphql(q)


def _batch(client: HttpClient, repo: str, numbers: list[int]) -> tuple[dict[int, dict], list[int]]:
    """({number: record or {"missing": True}}, numbers to fetch over REST).
    Numbers with another GraphQL error are left out of both, so the next run retries them.
    A batch that fails outright (e.g. a response too big to build) is split in half."""
    try:
        j = _query(client, repo, numbers)
    except requests.HTTPError as e:
        if len(numbers) == 1:
            log.warning("%s#%s: GraphQL failed (%s); using REST", repo, numbers[0], e)
            return {}, numbers
        mid = len(numbers) // 2
        a, ra = _batch(client, repo, numbers[:mid])
        b, rb = _batch(client, repo, numbers[mid:])
        return {**a, **b}, ra + rb
    data = (j.get("data") or {}).get("repository") or {}
    errors = j.get("errors") or []
    not_found = {e["path"][1] for e in errors if e.get("type") == "NOT_FOUND" and len(e.get("path") or []) >= 2}
    other = [e for e in errors if e.get("type") != "NOT_FOUND"]
    if other:
        log.warning("%s GraphQL errors: %s", repo, str(other[:2])[:300])
    out, rest = {}, []
    for n in numbers:
        node = data.get(f"n{n}")
        if node:
            rec, complete = _norm(repo, node)
            if complete:
                out[n] = rec
            else:
                rest.append(n)
        elif f"n{n}" in not_found:
            out[n] = {"repo": repo, "number": n, "missing": True}
    return out, rest


# ------------------------------------------------------------------ REST
def fetch_rest(client: HttpClient, repo: str, number: int) -> dict | None:
    """The whole discussion over REST (3 paginated calls plus one for the PR)."""
    base = f"{config.GITHUB_API}/repos/{repo}/pulls/{number}"
    pr = client.get_json(base, allow_missing=True)
    if pr is None:
        return {"repo": repo, "number": number, "missing": True}
    pages = 100
    return {"repo": repo, "number": number, "created_at": pr.get("created_at"), "merged_at": pr.get("merged_at"),
            "closed_at": pr.get("closed_at"), "source": "rest",
            "comments": [_comment(c) for c in client.get_paginated(
                f"{config.GITHUB_API}/repos/{repo}/issues/{number}/comments", max_pages=pages)],
            "reviews": [{"author": _login(r.get("user")), "state": r.get("state"),
                         "submitted_at": r.get("submitted_at"), "body": r.get("body") or ""}
                        for r in client.get_paginated(f"{base}/reviews", max_pages=pages)],
            "review_comments": [_comment(c) for c in client.get_paginated(f"{base}/comments", max_pages=pages)]}


# ------------------------------------------------------------------ driver
def wanted(project: Project) -> dict[str, list[int]]:
    """{issue_id: [fix PR number]} for every instance whose fix is a PR."""
    path = config.PROCESSED_DIR / f"{project.name}_labels.csv"
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["fix_kind"] == "pr" and row["primary_pr"]:
                out[row["issue_id"]] = [int(float(row["primary_pr"]))]
    return out


def run_project(project: Project, client: HttpClient, issue_ids: list[str] | None = None) -> dict:
    """Fetch what is missing; safe to stop and re-run."""
    repo = project.github_repo
    want = wanted(project)
    if issue_ids:
        want = {i: want[i] for i in issue_ids if i in want}
    recs: dict[str, dict] = {}
    need: dict[int, list[str]] = {}
    for i, numbers in want.items():
        rec = load_review(project, i) or {"issue_id": i, "prs": {}}
        todo = [n for n in numbers if pr_key(repo, n) not in rec["prs"]]
        if todo:
            recs[i] = rec
            for n in todo:
                need.setdefault(n, []).append(i)
    nums = sorted(need)
    stats = {"instances": len(want), "to_fetch": len(nums), "graphql": 0, "rest": 0, "missing": 0, "failed": 0}
    log.info("%s: %d PRs to fetch (%d instances)", project.name, len(nums), len(want))

    def store(n: int, d: dict) -> None:
        for i in need[n]:
            recs[i]["prs"][pr_key(repo, n)] = d
            save_review(project, i, recs[i])

    for k in range(0, len(nums), BATCH):
        part = nums[k:k + BATCH]
        got, rest = _batch(client, repo, part)
        for n, d in got.items():
            store(n, d)
            stats["missing" if d.get("missing") else "graphql"] += 1
        for n in rest:
            d = fetch_rest(client, repo, n)
            store(n, d)
            stats["missing" if d.get("missing") else "rest"] += 1
        stats["failed"] += len(part) - len(got) - len(rest)
        if (k // BATCH) % 50 == 0:
            log.info("%s: %d/%d PRs, %s", project.name, min(k + BATCH, len(nums)), len(nums), stats)
    stats["graphql_calls"] = client.gql_calls
    return stats
