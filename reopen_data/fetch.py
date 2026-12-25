"""Fetch raw tracker + GitHub data for GitBugs issues into data/raw/<project>/<issue_id>.json.

Each file is written atomically after every issue, so an interrupted run (or a
GitHub rate-limit stop) resumes where it left off. Jira data and GitHub data
are tracked separately: run once with --skip-github to collect labels cheaply,
then again without it to add PRs/diffs for the issues you keep.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from . import config, github, jira
from .client import AuthError, HostUnreachable, HttpClient, RateLimited
from .config import Project

log = logging.getLogger(__name__)

RESOLVED_BY_PR_RE = re.compile(r"resolved by pull request\s+#?(\d+)", re.I)
COMMIT_URL_RE = re.compile(r"/repos/([\w.-]+/[\w.-]+)/commits/([0-9a-f]{40})")
ISSUE_URL_RE = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/(?:pull|issues)/(\d+)")


def raw_path(project: Project, issue_id: str) -> Path:
    return config.RAW_DIR / project.name / f"{issue_id}.json"


def load_raw(project: Project, issue_id: str) -> dict | None:
    p = raw_path(project, issue_id)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_raw(project: Project, issue_id: str, rec: dict) -> None:
    p = raw_path(project, issue_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ Jira
def jira_pr_refs(project: Project, issue: dict) -> list[dict]:
    """GitHub PRs linked from a Jira issue (remote links, bot comments, history)."""
    refs: dict[tuple[str, int], dict] = {}

    def add(repo: str, num: int, source: str, when: str | None):
        r = refs.setdefault((repo, num), {"repo": repo, "number": num, "sources": [], "first_seen": when})
        if source not in r["sources"]:
            r["sources"].append(source)
        if when and (r["first_seen"] is None or when < r["first_seen"]):
            r["first_seen"] = when

    link_times = {}  # remote links carry no timestamp; the changelog does
    for h in issue["changelog"]:
        for it in h["items"]:
            if it["field"] == "RemoteIssueLink" and it["to"]:
                m = re.search(r"Pull Request #(\d+)", it["to"])
                if m:
                    link_times.setdefault(int(m.group(1)), h["created"])
    for rl in issue["remotelinks"]:
        for m in github.PR_URL_RE.finditer(rl.get("url") or ""):
            n = int(m.group(3))
            add(f"{m.group(1)}/{m.group(2)}", n, "remotelink", link_times.get(n))
    for c in issue["comments"]:
        for m in github.PR_URL_RE.finditer(c["body"]):
            add(f"{m.group(1)}/{m.group(2)}", int(m.group(3)), "comment", c["created"])
        for m in RESOLVED_BY_PR_RE.finditer(c["body"]):  # Spark: "Issue resolved by pull request 40153"
            add(project.github_repo, int(m.group(1)), "resolved_by_comment", c["created"])

    same_repo = lambda r: r["repo"].lower() == project.github_repo.lower()
    return sorted(refs.values(), key=lambda r: (not same_repo(r), r["first_seen"] or "", r["number"]))


def fetch_jira_record(client: HttpClient, project: Project, issue_id: str, rec: dict | None,
                      skip_github: bool) -> dict:
    rec = rec or {"project": project.name, "tracker": "jira", "issue_id": issue_id}
    if "issue" not in rec:
        issue = jira.fetch_issue(client, issue_id)
        if issue is None:
            return {**rec, "missing": True, "fetched_at": _now()}
        rec.update(issue=issue, pr_refs=jira_pr_refs(project, issue), fetched_at=_now())
    if not skip_github and not rec.get("github_done"):
        _fetch_prs(client, rec, rec["pr_refs"][: config.MAX_PRS_PER_ISSUE])
        rec["github_done"] = True
    return rec


def _fetch_prs(client: HttpClient, rec: dict, refs: list[dict]) -> None:
    """Fetch PRs not yet in rec['prs']; saves progress into rec even if interrupted."""
    rec.setdefault("prs", [])
    have = {(p["repo"].lower(), p["number"]) for p in rec["prs"]}
    for ref in refs:
        if (ref["repo"].lower(), ref["number"]) in have:
            continue
        pr = github.fetch_pr(client, ref["repo"], ref["number"])
        rec["prs"].append(pr or {"repo": ref["repo"], "number": ref["number"], "missing": True})


# ------------------------------------------------------------------ GitHub issues (VS Code)
def github_refs(project: Project, issue: dict) -> tuple[list[dict], list[dict]]:
    """Linked PRs and commits in the project's own repo, most likely fixes first."""
    repo = project.github_repo.lower()
    prs: dict[int, dict] = {}
    commits: dict[str, dict] = {}
    for e in issue["timeline"]:
        src = e.get("source")
        if e["event"] == "cross-referenced" and src and src["is_pr"]:
            m = ISSUE_URL_RE.search(src.get("html_url") or "")
            if m and m.group(1).lower() == repo:
                prs.setdefault(int(m.group(2)), {"repo": project.github_repo, "number": int(m.group(2)),
                                                 "merged_at": src.get("merged_at"),
                                                 "first_seen": e["created_at"]})
        if e.get("commit_id") and e["event"] in ("closed", "referenced"):
            m = COMMIT_URL_RE.search(e.get("commit_url") or "")
            if m and m.group(1).lower() == repo:  # skip commits that live only in forks
                c = commits.setdefault(e["commit_id"], {"sha": e["commit_id"], "closing": False,
                                                        "first_seen": e["created_at"]})
                c["closing"] |= e["event"] == "closed"
    pr_list = sorted(prs.values(), key=lambda p: (p["merged_at"] is None, p["first_seen"]))
    commit_list = sorted(commits.values(), key=lambda c: (not c["closing"], c["first_seen"]))
    return pr_list, commit_list


def fetch_github_record(client: HttpClient, project: Project, issue_id: str, rec: dict | None,
                        skip_github: bool) -> dict:
    """`skip_github` here means labels-only: issue + timeline, no linked PRs/commits."""
    rec = rec or {"project": project.name, "tracker": "github", "issue_id": issue_id}
    if "issue" not in rec:
        issue = github.fetch_issue(client, project.github_repo, int(issue_id))
        if issue is None:
            return {**rec, "missing": True, "fetched_at": _now()}
        pr_refs, commit_refs = github_refs(project, issue)
        rec.update(issue=issue, pr_refs=pr_refs, commit_refs=commit_refs, fetched_at=_now())
    if not skip_github and not rec.get("github_done"):
        _fetch_prs(client, rec, rec["pr_refs"][: config.MAX_PRS_PER_ISSUE])
        rec.setdefault("commits", [])
        have = {c["sha"] for c in rec["commits"]}
        for ref in rec["commit_refs"][: config.MAX_COMMITS_PER_ISSUE]:
            if ref["sha"] not in have:
                c = github.fetch_commit(client, project.github_repo, ref["sha"])
                rec["commits"].append({**(c or {"sha": ref["sha"], "missing": True}),
                                       "closing": ref["closing"]})
        rec["github_done"] = True
    return rec


# ------------------------------------------------------------------ driver
def is_complete(rec: dict | None, skip_github: bool) -> bool:
    if rec is None:
        return False
    if rec.get("missing"):
        return True
    return "issue" in rec and (skip_github or rec.get("github_done", False))


def fetch_project(project: Project, issue_ids: list[str], client: HttpClient, skip_github: bool = False,
                  refresh: bool = False, workers: int = 1) -> dict:
    fn = fetch_jira_record if project.tracker == "jira" else fetch_github_record
    todo = [i for i in issue_ids if refresh or not is_complete(load_raw(project, i), skip_github)]
    stats = {"requested": len(issue_ids), "already_cached": len(issue_ids) - len(todo),
             "fetched": 0, "missing": 0, "errors": 0, "stopped": False}
    stop = threading.Event()
    lock = threading.Lock()

    def work(issue_id: str) -> None:
        if stop.is_set():
            return
        rec = None if refresh else load_raw(project, issue_id)
        # Create the record up front: fetchers fill it in place, so partial
        # progress survives a RateLimited raised half-way through.
        rec = rec or {"project": project.name, "tracker": project.tracker, "issue_id": issue_id}
        try:
            rec = fn(client, project, issue_id, rec, skip_github)
            save_raw(project, issue_id, rec)
            with lock:
                stats["missing" if rec.get("missing") else "fetched"] += 1
        except (RateLimited, HostUnreachable, AuthError) as e:
            stop.set()
            with lock:
                stats["stopped"] = str(e)
            if rec and "issue" in rec:
                save_raw(project, issue_id, rec)  # keep partial GitHub progress
        except Exception as e:  # keep going; one bad issue should not kill a long run
            log.error("%s %s: %s: %s", project.name, issue_id, type(e).__name__, e)
            with lock:
                stats["errors"] += 1

    done = [0]

    def work_logged(issue_id: str) -> None:
        work(issue_id)
        with lock:
            done[0] += 1
            if done[0] % 250 == 0 or done[0] == len(todo):
                log.info("%s: %d/%d issues (%s), GitHub remaining=%s", project.name, done[0], len(todo),
                         "labels" if skip_github else "full", client.gh_remaining)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        # tqdm hides itself when output is not a terminal (e.g. a detached run with a log file)
        list(tqdm(ex.map(work_logged, todo), total=len(todo), desc=project.name, unit="issue", disable=None))
    stats["github_calls"] = client.gh_calls
    return stats
