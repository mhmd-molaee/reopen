"""End-to-end, resumable collection of everything the predictor needs.

Lanes run concurrently because they use different budgets:
  clone   : git clones of every repo (network/disk only)
  jira    : Jira data for all selected Jira issues (Apache Jira, no GitHub)
  vscode  : VS Code issue + timeline for all selected issues (GitHub)
Then, per tracker, a quick no-repo build gives provisional labels, and GitHub
enrichment (PRs, diffs, commits) runs in priority order: issues with any
reopen first, then the rest round-robin across projects in chunks.
  submission : alongside, every 30 min, GraphQL data on each fix PR as it was
               when opened (own budget) + git fetch of the PR heads
Stopping at any point therefore leaves a usable dataset; re-running resumes.
A final build (with repos) writes data/processed/.
"""
from __future__ import annotations

import csv
import logging
import random
import threading

from . import config, gitbugs, repos, submission
from .build import build_project
from .client import AuthError, HostUnreachable, HttpClient, RateLimited
from .config import Project
from .fetch import fetch_project

log = logging.getLogger(__name__)


def queue_ids(project: Project, seed: int = 0) -> tuple[list[str], list[str]]:
    """(issues with any reopen, all others shuffled) from the latest labels CSV."""
    path = config.PROCESSED_DIR / f"{project.name}_labels.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first = [r["issue_id"] for r in rows if int(r["n_reopens_total"]) > 0]
    rest = [r["issue_id"] for r in rows if int(r["n_reopens_total"]) == 0]
    random.Random(seed).shuffle(rest)
    return first, rest


def _lane(name: str, fn, errors: list) -> threading.Thread:
    def run():
        try:
            log.info("lane %s: start", name)
            fn()
            log.info("lane %s: done", name)
        except Exception:
            log.exception("lane %s failed", name)
            errors.append(name)
    t = threading.Thread(target=run, name=name, daemon=False)
    t.start()
    return t


def enrich(projects: list[Project], client: HttpClient, chunk: int = 200, workers: int = 2) -> None:
    queues = {p.name: queue_ids(p) for p in projects}
    for p in projects:  # likely positives first
        first = queues[p.name][0]
        log.info("%s: enriching %d issues with reopens", p.name, len(first))
        log.info("%s: %s", p.name, fetch_project(p, first, client, workers=workers))
    rest = {p.name: queues[p.name][1][: config.MAX_NEGATIVES_ENRICHED.get(p.name)] for p in projects}
    for p in projects:
        if p.name in config.MAX_NEGATIVES_ENRICHED:
            log.info("%s: enriching %d of %d never-reopened issues (MAX_NEGATIVES_ENRICHED)", p.name,
                     len(rest[p.name]), len(queues[p.name][1]))
    offset = 0
    while any(offset < len(r) for r in rest.values()):
        for p in projects:
            part = rest[p.name][offset:offset + chunk]
            if part:
                stats = fetch_project(p, part, client, workers=workers)
                log.info("%s: negatives %d-%d: %s", p.name, offset, offset + len(part), stats)
        offset += chunk


def run(project_names: list[str] | None = None, jira_workers: int = 1, gh_workers: int = 2,
        skip_clone: bool = False, partial_clone: bool = False) -> list[str]:
    projects = [config.PROJECTS[n] for n in (project_names or config.PROJECTS)]
    jira_ps = [p for p in projects if p.tracker == "jira"]
    gh_ps = [p for p in projects if p.tracker == "github"]
    token = config.github_token()
    if not token:
        log.warning("no GitHub token: enrichment will crawl at 60 requests/hour")
    errors: list[str] = []

    def clone_all():
        for p in projects:
            try:
                repos.clone_or_update(p, partial=partial_clone)
            except Exception:
                log.exception("clone of %s failed; its build will skip git-based commit linking", p.name)
                errors.append(f"clone:{p.name}")

    def jira_lane():
        jira_client = HttpClient(github_token=token)
        for p in jira_ps:
            ids = gitbugs.select_ids(p)
            log.info("%s: Jira data for %d issues", p.name, len(ids))
            log.info("%s: %s", p.name, fetch_project(p, ids, jira_client, skip_github=True, workers=jira_workers))
        for p in jira_ps:
            log.info("%s provisional build: %s", p.name, build_project(p, use_repo=False))
        enrich(jira_ps, HttpClient(github_token=token), workers=gh_workers)

    def github_lane():
        client = HttpClient(github_token=token)
        for p in gh_ps:
            ids = gitbugs.select_ids(p)
            random.Random(0).shuffle(ids)  # partial runs then cover all years evenly
            log.info("%s: issue + timeline for %d issues", p.name, len(ids))
            log.info("%s: %s", p.name, fetch_project(p, ids, client, skip_github=True, workers=gh_workers))
            log.info("%s provisional build: %s", p.name, build_project(p, use_repo=False))
        enrich(gh_ps, client, workers=gh_workers)

    enrich_done = threading.Event()

    def submission_lane():
        client = HttpClient(github_token=token)
        complete = {p.name: set() for p in projects}
        while True:
            last = enrich_done.is_set()  # read first: the final pass must see all enriched data
            for p in projects:
                try:
                    log.info("%s submission pass: %s", p.name, submission.run_project(p, client, complete[p.name]))
                except (RateLimited, HostUnreachable, AuthError, RuntimeError) as e:
                    log.error("%s submission pass stopped: %s", p.name, e)
            if last:
                return
            enrich_done.wait(1800)

    lanes = []
    if not skip_clone:
        lanes.append(_lane("clone", clone_all, errors))
    if jira_ps:
        lanes.append(_lane("jira", jira_lane, errors))
    if gh_ps:
        lanes.append(_lane("github", github_lane, errors))
    sub_lane = _lane("submission", submission_lane, errors)
    for t in lanes:
        t.join()
    enrich_done.set()
    sub_lane.join()

    for p in projects:
        log.info("%s final build: %s", p.name, build_project(p))
    log.info("pipeline finished; errors=%s", errors)
    return errors
