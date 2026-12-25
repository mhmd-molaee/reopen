"""GitHub REST fetchers: PRs (with diff and discussion), commits, issues and timelines."""
from __future__ import annotations

import re

import requests

from . import config
from .client import HttpClient

API = config.GITHUB_API
PR_URL_RE = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)", re.I)
DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.M)


def _login(u: dict | None) -> str | None:
    return (u or {}).get("login")


def _truncate(text: str, limit: int = config.MAX_DIFF_CHARS) -> tuple[str, bool]:
    return (text[:limit], True) if len(text) > limit else (text, False)


def _comment(c: dict) -> dict:
    out = {"id": c.get("id"), "author": _login(c.get("user")), "created_at": c.get("created_at"),
           "updated_at": c.get("updated_at"), "body": c.get("body") or ""}
    if "path" in c:  # review comment anchored to code
        out.update(path=c.get("path"), line=c.get("line") or c.get("original_line"),
                   diff_hunk=c.get("diff_hunk"), in_reply_to=c.get("in_reply_to_id"))
    return out


def fetch_pr(client: HttpClient, repo: str, number: int) -> dict | None:
    base = f"{API}/repos/{repo}/pulls/{number}"
    pr = client.get_json(base, allow_missing=True)
    if pr is None:
        return None

    diff, files, truncated = "", [], False
    try:
        r = client.get(base, accept="application/vnd.github.diff", allow_missing=True)
        diff, truncated = _truncate(r.text if r is not None else "")  # None: PR from a deleted fork
        files = [m.group(2) for m in DIFF_FILE_RE.finditer(diff)]
    except (requests.HTTPError, requests.exceptions.ChunkedEncodingError) as e:
        # 406/422: diff too large for the diff media type; ChunkedEncodingError: a huge
        # (100+ MB) diff whose download broke off. Fall back to the per-file listing.
        if isinstance(e, requests.HTTPError) and (e.response is None or e.response.status_code not in (406, 422)):
            raise
        flist = client.get_paginated(f"{base}/files")
        files = [f["filename"] for f in flist]
        diff, truncated = _truncate("".join(
            f"diff --git a/{f['filename']} b/{f['filename']}\n{f.get('patch', '')}\n" for f in flist))

    out = {
        "repo": repo, "number": number, "html_url": pr.get("html_url"),
        "title": pr.get("title"), "body": pr.get("body") or "", "author": _login(pr.get("user")),
        "state": pr.get("state"), "created_at": pr.get("created_at"), "closed_at": pr.get("closed_at"),
        "merged_at": pr.get("merged_at"), "merge_commit_sha": pr.get("merge_commit_sha"),
        "base": {"ref": pr["base"]["ref"], "sha": pr["base"]["sha"]},
        "head": {"ref": pr["head"]["ref"], "sha": pr["head"]["sha"]},
        "additions": pr.get("additions"), "deletions": pr.get("deletions"),
        "changed_files": pr.get("changed_files"), "files": files,
        "diff": diff, "diff_truncated": truncated,
        "discussion_fetched": config.FETCH_PR_DISCUSSION,
    }
    if config.FETCH_PR_DISCUSSION:  # post-submission text: audit only, never a model input
        out["comments"] = [_comment(c) for c in client.get_paginated(f"{API}/repos/{repo}/issues/{number}/comments")]
        out["review_comments"] = [_comment(c) for c in client.get_paginated(f"{base}/comments")]
        out["reviews"] = [{"author": _login(r.get("user")), "state": r.get("state"),
                           "submitted_at": r.get("submitted_at"), "body": r.get("body") or ""}
                          for r in client.get_paginated(f"{base}/reviews")]
    return out


def fetch_commit(client: HttpClient, repo: str, sha: str) -> dict | None:
    try:
        c = client.get_json(f"{API}/repos/{repo}/commits/{sha}", allow_missing=True)
    except requests.HTTPError as e:  # 422 "No commit found": commit no longer in the repo
        if e.response is None or e.response.status_code != 422:
            raise
        c = None
    if c is None:
        return None
    files = c.get("files") or []
    diff, truncated = _truncate("".join(
        f"diff --git a/{f['filename']} b/{f['filename']}\n{f.get('patch', '')}\n" for f in files))
    return {
        "repo": repo, "sha": c["sha"], "html_url": c.get("html_url"),
        "message": c["commit"]["message"],
        "authored_at": c["commit"]["author"]["date"], "committed_at": c["commit"]["committer"]["date"],
        "parents": [p["sha"] for p in c.get("parents", [])],
        "files": [f["filename"] for f in files], "diff": diff, "diff_truncated": truncated,
    }


def _timeline_event(e: dict) -> dict:
    out = {"event": e.get("event"), "created_at": e.get("created_at") or e.get("submitted_at"),
           "actor": _login(e.get("actor") or e.get("user"))}
    for k in ("commit_id", "commit_url", "state_reason"):
        if e.get(k):
            out[k] = e[k]
    if e.get("label"):
        out["label"] = e["label"].get("name")
    if e.get("rename"):
        out["rename"] = e["rename"]
    if e.get("event") == "commented":
        out["body"] = e.get("body") or ""
    src = (e.get("source") or {}).get("issue")
    if src:
        pr = src.get("pull_request")
        out["source"] = {"html_url": src.get("html_url"), "number": src.get("number"),
                         "title": src.get("title"), "is_pr": pr is not None,
                         "merged_at": (pr or {}).get("merged_at"),
                         "repo": (src.get("repository") or {}).get("full_name")}
    return out


def fetch_issue(client: HttpClient, repo: str, number: int) -> dict | None:
    """GitHub issue plus its full timeline (comments, close/reopen, references)."""
    iss = client.get_json(f"{API}/repos/{repo}/issues/{number}", allow_missing=True)
    if iss is None:
        return None
    timeline = client.get_paginated(f"{API}/repos/{repo}/issues/{number}/timeline")
    return {
        "repo": repo, "number": number, "html_url": iss.get("html_url"),
        "title": iss.get("title"), "body": iss.get("body") or "", "author": _login(iss.get("user")),
        "state": iss.get("state"), "state_reason": iss.get("state_reason"),
        "labels": [l["name"] for l in iss.get("labels", [])],
        "milestone": (iss.get("milestone") or {}).get("title"),
        "created_at": iss.get("created_at"), "closed_at": iss.get("closed_at"),
        "updated_at": iss.get("updated_at"),
        "timeline": [_timeline_event(e) for e in timeline],
    }
