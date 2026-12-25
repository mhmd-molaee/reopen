"""Local bare clones of each project's repository, kept apart from the issue data.

The clones serve two purposes:
  1. Linking Jira issues to fix commits (`git log --grep KEY-123`). Apache
     projects often land fixes without a GitHub "merge" (e.g. Spark's merge
     script closes the PR and pushes a commit), so PR metadata alone misses them.
  2. RAG: reading any file at any revision (the fix commit, its parent, ...)
     without checking out a working tree, e.g. to retrieve unmodified callers.
"""
from __future__ import annotations

import logging
import re
import subprocess
import threading
from pathlib import Path

from . import config
from .config import Project

log = logging.getLogger(__name__)


def repo_path(project: Project) -> Path:
    return config.REPOS_DIR / f"{project.name}.git"


def has_repo(project: Project) -> bool:
    return (repo_path(project) / "HEAD").exists()


def default_ref(project: Project) -> str:
    """Full name of the default branch (e.g. refs/heads/trunk). Plain 'HEAD' is
    ambiguous in repos that also have a branch called HEAD (Hadoop does)."""
    return git(project, "symbolic-ref", "HEAD").strip()


def git(project: Project, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "--git-dir", str(repo_path(project)), *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {r.stderr.strip()[:500]}")
    return r.stdout


def clone_or_update(project: Project, partial: bool = False) -> Path:
    """Bare clone of all branches (no PR refs). `partial` skips file contents
    until they are read (much smaller, but `git grep` over a whole tree gets slow)."""
    path = repo_path(project)
    if has_repo(project):
        log.info("updating %s", path)
        subprocess.run(["git", "--git-dir", str(path), "fetch", "--prune", "--tags", "origin"], check=True)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--bare"]
    if partial:
        cmd.append("--filter=blob:none")
    cmd += [f"https://github.com/{project.github_repo}.git", str(path)]
    log.info("cloning %s -> %s", project.github_repo, path)
    subprocess.run(cmd, check=True)
    # Bare clones have no fetch refspec; add one so later `fetch` updates branches.
    subprocess.run(["git", "--git-dir", str(path), "config", "remote.origin.fetch",
                    "+refs/heads/*:refs/heads/*"], check=True)
    return path


# ------------------------------------------------------------ commit lookup
def _log(project: Project, revs: list[str], grep: str) -> list[dict]:
    out = git(project, "log", *revs, "-E", f"--grep={grep}",
              "--format=%H%x1f%cI%x1f%aI%x1f%P%x1f%s%x1e")
    commits = []
    for rec in out.split("\x1e"):
        rec = rec.strip()
        if rec:
            sha, cdate, adate, parents, subject = rec.split("\x1f", 4)
            commits.append({"sha": sha, "committed_at": cdate, "authored_at": adate,
                            "parents": parents.split(), "subject": subject})
    return commits


_INDEX: dict[str, dict[str, list[dict]]] = {}
_INDEX_LOCK = threading.Lock()


def commit_index(project: Project) -> dict[str, list[dict]]:
    """Issue key -> commits mentioning it, built from one pass over all branches.
    (Grepping per issue costs seconds each on Spark; this is one ~minute scan.)"""
    with _INDEX_LOCK:
        if project.name in _INDEX:
            return _INDEX[project.name]
        log.info("indexing commits of %s", repo_path(project))
        main = set(git(project, "rev-list", default_ref(project)).split())
        key_re = re.compile(rf"\b{re.escape(project.jira_key)}-(\d+)(?!\d)", re.I)
        # --branches, not --all: refs/pull/* (fetched for submission diffs) hold PR-branch
        # commits that never landed; counting them would move fix times earlier.
        out = git(project, "log", "--branches", "--format=%H%x1f%cI%x1f%aI%x1f%P%x1f%s%x1f%B%x1e")
        index: dict[str, list[dict]] = {}
        for rec in out.split("\x1e"):
            rec = rec.strip()
            if not rec:
                continue
            sha, cdate, adate, parents, subject, body = rec.split("\x1f", 5)
            c = {"sha": sha, "committed_at": cdate, "authored_at": adate, "parents": parents.split(),
                 "subject": subject, "message": body, "on_default_branch": sha in main}
            for num in {m.group(1) for m in key_re.finditer(body)}:
                index.setdefault(f"{project.jira_key}-{num}", []).append(c)
        for commits in index.values():
            commits.sort(key=lambda c: c["committed_at"])
        _INDEX[project.name] = index
        log.info("%s: %d issue keys referenced by commits", project.name, len(index))
        return index


def find_commits(project: Project, issue_key: str) -> list[dict]:
    """Commits whose message mentions `issue_key` (e.g. SPARK-42547), oldest first.
    `on_default_branch` separates the main fix from backports to release branches."""
    return [dict(c) for c in commit_index(project).get(issue_key.upper(), [])]


def find_commits_mentioning_issue(project: Project, number: int) -> list[dict]:
    """GitHub-style references ('Fixes #123', 'microsoft/vscode#123')."""
    return sorted(_log(project, [default_ref(project)], f"#{number}([^0-9]|$)"), key=lambda c: c["committed_at"])


def commit_diff(project: Project, sha: str, max_chars: int = config.MAX_DIFF_CHARS) -> dict:
    msg = git(project, "show", "-s", "--format=%B", sha)
    files = [l for l in git(project, "show", "--format=", "--name-only", sha).splitlines() if l]
    # --no-textconv: Git for Windows converts *.pdf/*.doc via temp files ("unable to
    # create temp-file" on some paths); the raw diff is what we want anyway.
    diff = git(project, "show", "--format=", "--patch", "--first-parent", "--no-textconv", sha)
    return {"sha": sha, "message": msg, "files": files, "diff": diff[:max_chars],
            "diff_truncated": len(diff) > max_chars}


def changed_lines(project: Project, sha: str) -> str:
    """The added and removed lines of a commit. Equal for a clean cherry-pick, whatever its context."""
    diff = git(project, "show", "--format=", "--no-color", "--no-textconv", sha, check=False)
    return "\n".join(l for l in diff.split("\n") if l[:1] in ("+", "-") and not l.startswith(("+++ ", "--- ")))


def has_commit(project: Project, sha: str) -> bool:
    return bool(sha) and subprocess.run(
        ["git", "--git-dir", str(repo_path(project)), "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True).returncode == 0


def existing_commits(project: Project, shas: list[str]) -> set[str]:
    """The subset of `shas` present locally as commits (one git call)."""
    shas = [s for s in shas if s]
    if not shas:
        return set()
    r = subprocess.run(["git", "--git-dir", str(repo_path(project)), "cat-file", "--batch-check"],
                       input="\n".join(shas) + "\n", capture_output=True, text=True)
    return {line.split()[0] for line in r.stdout.splitlines() if line.endswith(tuple("0123456789"))
            and line.split()[1] == "commit"}


def rev_parse(project: Project, rev: str) -> str | None:
    out = git(project, "rev-parse", "--verify", "-q", f"{rev}^{{commit}}", check=False).strip()
    return out or None


def range_diff(project: Project, base: str, head: str, max_chars: int = config.MAX_DIFF_CHARS) -> dict:
    """Diff of a PR as of `head` against the commit it was based on."""
    diff = git(project, "diff", "--no-color", "--no-ext-diff", "--no-textconv", base, head)
    files = [l for l in git(project, "diff", "--name-only", base, head).splitlines() if l]
    return {"diff": diff[:max_chars], "files": files, "diff_truncated": len(diff) > max_chars}


def pr_head_refs(project: Project) -> set[int]:
    out = git(project, "for-each-ref", "--format=%(refname)", "refs/pull/", check=False)
    return {int(r.split("/")[2]) for r in out.split() if r.endswith("/head")}


def fetch_pr_heads(project: Project, numbers: list[int], batch: int = 200) -> list[int]:
    """Fetch refs/pull/<n>/head (the PR branch, incl. fork PRs) into the clone so
    the diff as submitted can be computed locally. Uses git, not the API budget.
    Returns the numbers GitHub has no such ref for; network errors are raised."""
    have = pr_head_refs(project)
    todo = sorted(set(numbers) - have)
    path = str(repo_path(project))

    def fetch(nums: list[int]) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "--git-dir", path, "fetch", "--no-tags", "--quiet", "origin",
                               *[f"+refs/pull/{n}/head:refs/pull/{n}/head" for n in nums]],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")

    absent = []
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        if fetch(part).returncode == 0:
            continue
        for n in part:  # one missing ref fails the whole batch: retry singly
            r = fetch([n])
            if r.returncode == 0:
                continue
            if "couldn't find remote ref" in r.stderr:
                absent.append(n)
            else:
                raise RuntimeError(f"git fetch refs/pull/{n}/head failed: {r.stderr.strip()[:300]}")
    if todo:
        log.info("%s: fetched %d PR heads (%d absent on GitHub)", project.name, len(todo) - len(absent), len(absent))
    return absent


# ------------------------------------------------------------ RAG helpers
def read_file(project: Project, rev: str, path: str) -> str | None:
    """Contents of `path` at revision `rev` (None if it does not exist there)."""
    r = subprocess.run(["git", "--git-dir", str(repo_path(project)), "show", f"{rev}:{path}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout if r.returncode == 0 else None


def list_files(project: Project, rev: str) -> list[str]:
    return git(project, "ls-tree", "-r", "--name-only", rev).splitlines()


def grep(project: Project, rev: str, pattern: str, pathspecs: list[str] | None = None,
         fixed: bool = False) -> list[tuple[str, int, str]]:
    """`git grep` at a revision. Returns (path, line_no, line) tuples."""
    args = ["grep", "-n", "-I", "-F" if fixed else "-E", "-e", pattern, rev]
    if pathspecs:
        args += ["--", *pathspecs]
    out = git(project, *args, check=False)
    hits = []
    for line in out.splitlines():
        # format: <rev>:<path>:<lineno>:<text>
        _, path, lineno, text = line.split(":", 3)
        hits.append((path, int(lineno), text))
    return hits
