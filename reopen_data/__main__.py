"""CLI:  python -m reopen_data <command> ...

  fetch       download tracker + GitHub data for GitBugs issues -> data/raw/<project>/
  clone       bare-clone / update project repositories        -> repos/<project>.git
  submission  fix PRs as they were when opened (t*)           -> data/raw_submission/<project>/
  build       label + inputs as of t* (fix submission)        -> data/processed/<project>.jsonl
  review      fix PRs' review discussion up to the merge         -> data/raw_review/<project>/
  roster      every Jira issue's reporter/assignee/dates      -> data/raw_roster/<project>.jsonl
              (+ linked issues of other projects that a fix broke -> data/raw_roster/linked.jsonl)
  pipeline    all of the above, resumable
  status      show what has been fetched so far
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import config, gitbugs, repos
from .build import build_project
from .client import HttpClient
from .fetch import fetch_project, load_raw


def _projects(names: list[str]) -> list[config.Project]:
    if names == ["all"]:
        return list(config.PROJECTS.values())
    bad = [n for n in names if n not in config.PROJECTS]
    if bad:
        sys.exit(f"unknown project(s) {bad}; choose from {list(config.PROJECTS)} or 'all'")
    return [config.PROJECTS[n] for n in names]


def _read_ids(path: str | None) -> list[str] | None:
    if not path:
        return None
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def cmd_fetch(a) -> None:
    token = config.github_token()
    if not token and not a.skip_github:
        logging.warning("No GitHub token: limited to 60 GitHub requests/hour. "
                        "Set GITHUB_TOKEN in reopen_data/local_settings.py or the environment.")
    client = HttpClient(github_token=token, max_wait=a.max_wait)
    ids = a.ids or _read_ids(a.ids_file)
    for p in _projects(a.project):
        res = None if a.all_resolutions else gitbugs.DEFAULT_RESOLUTIONS
        todo = gitbugs.select_ids(p, sample=a.sample, seed=a.seed, ids=ids, resolutions=res, limit=a.limit)
        stats = fetch_project(p, todo, client, skip_github=a.skip_github, refresh=a.refresh, workers=a.workers)
        print(p.name, json.dumps(stats))
        if stats["stopped"]:
            print(stats["stopped"])
            break


def cmd_clone(a) -> None:
    for p in _projects(a.project):
        t = time.time()
        path = repos.clone_or_update(p, partial=a.partial)
        print(f"{p.name}: {path} ({time.time() - t:.0f} s)")


def cmd_build(a) -> None:
    use_repo = False if a.no_repo else None
    for p in _projects(a.project):
        print(p.name, json.dumps(build_project(p, _read_ids(a.ids_file), use_repo=use_repo)))


def cmd_pipeline(a) -> None:
    from . import pipeline
    log_dir = config.DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    names = [p.name for p in _projects(a.project)]
    errors = pipeline.run(names, jira_workers=a.jira_workers, gh_workers=a.github_workers,
                          skip_clone=a.skip_clone, partial_clone=a.partial_clone)
    sys.exit(1 if errors else 0)


def cmd_submission(a) -> None:
    from . import submission
    client = HttpClient(github_token=config.github_token())
    for p in _projects(a.project):
        print(p.name, json.dumps(submission.run_project(p, client)))


def cmd_review(a) -> None:
    from . import review
    client = HttpClient(github_token=config.github_token())
    for p in _projects(a.project):
        if p.github_repo:
            print(p.name, json.dumps(review.run_project(p, client, issue_ids=_read_ids(a.ids_file))))


def cmd_roster(a) -> None:
    from . import jira
    client = HttpClient()
    config.ROSTER_DIR.mkdir(parents=True, exist_ok=True)
    for p in _projects(a.project):
        if p.tracker != "jira":
            print(f"{p.name}: not a Jira project; its experience features use data/raw/ instead")
            continue
        out = config.ROSTER_DIR / f"{p.name}.jsonl"
        if out.exists() and not a.refresh:
            print(f"{p.name}: cached at {out} (use --refresh)")
            continue
        rows = jira.fetch_roster(client, p.jira_key)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(out)
        print(f"{p.name}: {len(rows)} issues -> {out}")
    _roster_linked(client, [p for p in _projects(a.project) if p.tracker == "jira"])


def _roster_linked(client, projects) -> None:
    """Roster rows of issues in other Jira projects that a studied issue is linked as breaking
    or causing (HADOOP -> HDFS, HBASE -> PHOENIX): `build` needs their type and creation date
    (`build.caused_later`). Cached in data/raw_roster/linked.jsonl."""
    from . import build, jira
    from .fetch import load_raw
    known = build.roster()
    want = set()
    for p in projects:
        for f in (config.RAW_DIR / p.name).glob("*.json"):
            rec = load_raw(p, f.stem)
            if rec and "issue" in rec:
                want |= {key for _, key in build.caused_links(rec["issue"]) if key not in known}
    out = config.ROSTER_DIR / "linked.jsonl"
    with open(out, "a", encoding="utf-8") as f:
        for key in sorted(want):
            row = jira.fetch_roster_row(client, key)
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                known[key] = row
    print(f"linked issues in other projects: {len(want)} fetched -> {out}")


def cmd_status(a) -> None:
    for p in _projects(a.project):
        files = sorted((config.RAW_DIR / p.name).glob("*.json"))
        n_issue = n_gh = n_missing = 0
        for f in files:
            rec = load_raw(p, f.stem) or {}
            n_missing += bool(rec.get("missing"))
            n_issue += "issue" in rec
            n_gh += bool(rec.get("github_done"))
        print(f"{p.name:10s} raw={len(files):6d} issue={n_issue:6d} github_done={n_gh:6d} "
              f"missing={n_missing:4d} repo={'yes' if repos.has_repo(p) else 'no'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m reopen_data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="fetch issues, history, linked PRs and diffs")
    f.add_argument("project", nargs="+", help=f"{list(config.PROJECTS)} or 'all'")
    f.add_argument("--sample", type=int, help="random sample size per project")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--limit", type=int, help="take only the first N selected issues")
    f.add_argument("--ids", nargs="+", help="explicit GitBugs 'Issue id' values")
    f.add_argument("--ids-file", help="file with one issue id per line")
    f.add_argument("--all-resolutions", action="store_true", help="don't restrict to Fixed/completed")
    f.add_argument("--skip-github", "--labels-only", dest="skip_github", action="store_true",
                   help="labels stage only: Jira data (no GitHub at all) / VS Code issue+timeline; "
                        "re-run without it to add PRs, diffs and commits")
    f.add_argument("--refresh", action="store_true", help="re-fetch even if cached")
    f.add_argument("--workers", type=int, default=1, help="parallel issues (keep small; be polite)")
    f.add_argument("--max-wait", type=float, default=3700,
                   help="max seconds to sleep for a GitHub rate-limit reset before stopping")
    f.set_defaults(func=cmd_fetch)

    c = sub.add_parser("clone", help="bare-clone or update repositories for RAG / commit linking")
    c.add_argument("project", nargs="+")
    c.add_argument("--partial", action="store_true", help="blobless clone (smaller, slower to grep)")
    c.set_defaults(func=cmd_clone)

    b = sub.add_parser("build", help="label + filter raw data into data/processed/")
    b.add_argument("project", nargs="+")
    b.add_argument("--ids-file")
    b.add_argument("--no-repo", action="store_true", help="ignore local clones even if present")
    b.set_defaults(func=cmd_build)

    pl = sub.add_parser("pipeline", help="fetch everything: clones, labels, then GitHub enrichment (resumable)")
    pl.add_argument("project", nargs="*", default=["all"])
    pl.add_argument("--jira-workers", type=int, default=1)
    pl.add_argument("--github-workers", type=int, default=2)
    pl.add_argument("--skip-clone", action="store_true")
    pl.add_argument("--partial-clone", action="store_true")
    pl.set_defaults(func=cmd_pipeline)

    sm = sub.add_parser("submission", help="fix PRs as they were when opened (GraphQL) + git fetch of PR heads")
    sm.add_argument("project", nargs="*", default=["all"])
    sm.set_defaults(func=cmd_submission)

    rv = sub.add_parser("review", help="fix PRs' review discussion up to the merge (GraphQL, REST for long ones)")
    rv.add_argument("project", nargs="*", default=["all"])
    rv.add_argument("--ids-file", help="only these issue ids, one per line")
    rv.set_defaults(func=cmd_review)

    r = sub.add_parser("roster", help="every Jira issue's reporter/assignee/dates (people-experience features)")
    r.add_argument("project", nargs="*", default=["all"])
    r.add_argument("--refresh", action="store_true")
    r.set_defaults(func=cmd_roster)

    s = sub.add_parser("status", help="summarise fetched data")
    s.add_argument("project", nargs="*", default=["all"])
    s.set_defaults(func=cmd_status)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    a.func(a)


if __name__ == "__main__":
    main()
