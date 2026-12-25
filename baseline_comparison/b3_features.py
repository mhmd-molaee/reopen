"""B3 features: the change metrics of Kamei et al. (TSE 2013), computed for every instance of
data/processed/<project>.jsonl from a local bare clone of the project.

Kamei's 14 metrics, as of t*:
  Diffusion   ns       subsystems touched (first component of the path)
              nd       directories touched
              nf       files touched
              entropy  spread of the modified lines over the files: -sum p_k log2 p_k / log2(n)
                       (n = files with modified lines; 0 if n <= 1)
  Size        la, ld   lines added / deleted (git diff --numstat base..head; binary files skipped)
              lt       lines of the touched files before the change (at base_sha; new files = 0)
  Purpose     fix      patch title or description mentions "bug", "fix", "defect", "patch", or an
                       issue id (e.g. SPARK-123, #123)
  History     ndev     developers who changed the touched files before
              age      mean days since each touched file was last changed (files without any
                       earlier change are skipped; 0 if none has one)
              nuc      distinct commits that last changed the touched files
  Experience  exp      the developer's earlier commits
              rexp     the same, each weighted by 1 / (n + 1), n = whole years before t*
              sexp     the developer's earlier commits that touched a subsystem of this change

"Before" means: commits on the default branch (HEAD of the bare clone), merge commits excluded,
with a committer date before t*. The developer is the git author of the submitted head commit,
with the repository's .mailmap applied (%aN). Renames are not followed (--no-renames).

Only raw values are written here. Kamei's preprocessing (normalisation, log transform, removal
of nd and rexp, stepwise selection, undersampling) is done in b3.py.

Missing data (written as NaN; b3.py fills it with the train median):
  base_sha or head_sha not in the clone -> la, ld, nf, nd, ns, entropy from the diff stored in
      the jsonl (size_source = "jsonl"); lt is NaN if base_sha is missing; exp, rexp, sexp are
      NaN if head_sha is missing.
  no diff at all -> everything but fix is NaN (size_source = "none").

Output: baseline_comparison/output/features/b3_<project>.csv, one row per instance.

Usage:
  python -m baseline_comparison.b3_features all
  python -m baseline_comparison.b3_features hadoop --repos C:/path/to/repos --workers 8
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import subprocess
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reopen_data import config

from .common import OUT_DIR

log = logging.getLogger("b3_features")

PROJECTS = ["spark", "hbase", "hadoop", "cassandra", "vscode"]
DEFAULT_GIT = "git"                # from PATH
DEFAULT_REPOS = config.REPOS_DIR   # repos/, or REOPEN_REPOS_DIR
FEAT_DIR = OUT_DIR / "features"

DAY = 86400
YEAR = 365.25 * DAY
KEYWORD_RE = re.compile(r"\b(bug|fix|defect|patch)", re.IGNORECASE)
ISSUE_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b|#\d+")
COLUMNS = ["key", "ns", "nd", "nf", "entropy", "la", "ld", "lt", "fix", "ndev", "age", "nuc",
           "exp", "rexp", "sexp", "author", "size_source", "base_found", "head_found"]


# ======================================================================= helpers
def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def subsystem(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else ""


def directory(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def is_fix(text: str) -> int:
    return int(bool(KEYWORD_RE.search(text) or ISSUE_ID_RE.search(text)))


class Git:
    def __init__(self, exe: str, repo: Path):
        self.exe, self.repo = exe, str(repo)

    def run(self, *args: str, input: str | None = None) -> str:
        res = subprocess.run([self.exe, "-C", self.repo, "-c", "core.quotePath=false", *args], input=input,
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"git {' '.join(args[:2])} failed: {res.stderr.strip()[:300]}")
        return res.stdout

    def present(self, shas) -> set[str]:
        shas = sorted(s for s in shas if s)
        out = self.run("cat-file", "--batch-check", input="\n".join(shas) + "\n")
        return {l.split()[0] for l in out.splitlines() if l and not l.endswith("missing")}

    def authors(self, shas) -> dict[str, str]:
        """sha -> author name with .mailmap applied."""
        shas, out = sorted(shas), {}
        for i in range(0, len(shas), 400):
            txt = self.run("log", "--no-walk=unsorted", "--format=%H%x00%aN", *shas[i:i + 400])
            for line in txt.splitlines():
                h, _, a = line.partition("\x00")
                out[h] = a
        return out

    def numstat(self, base: str, head: str) -> list[tuple[str, int | None, int | None]]:
        out = self.run("diff", "--numstat", "-z", "--no-renames", base, head)
        rows = []
        for rec in out.split("\0"):
            if rec:
                a, d, path = rec.split("\t", 2)
                rows.append((path, None if a == "-" else int(a), None if d == "-" else int(d)))
        return rows


class Blobs:
    """Line counts of files at a revision, through one long-running `git cat-file --batch`."""

    def __init__(self, exe: str, repo: Path):
        self.proc = subprocess.Popen([exe, "-C", str(repo), "cat-file", "--batch"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lock = threading.Lock()

    def lines(self, rev: str, path: str) -> int:
        """0 if the file does not exist at rev (a new file)."""
        with self.lock:
            self.proc.stdin.write(f"{rev}:{path}\n".encode("utf-8"))
            self.proc.stdin.flush()
            header = self.proc.stdout.readline().decode("utf-8", errors="replace").split()
            if len(header) < 3 or header[-1] == "missing":
                return 0
            data = self.proc.stdout.read(int(header[2]) + 1)[:-1]   # content + trailing newline
        if header[1] != "blob":
            return 0
        return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def numstat_from_diff(diff: str) -> list[tuple[str, int | None, int | None]]:
    """The same as `git diff --numstat`, counted from a stored unified diff (may be truncated)."""
    rows, cur, in_hunk = [], None, False
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*) b/(.*)$", line)
            cur = [m.group(2) if m else line[11:], 0, 0]
            rows.append(cur)
            in_hunk = False
        elif cur is None:
            continue
        elif line.startswith("@@"):
            in_hunk = True
        elif not in_hunk:
            if line.startswith("Binary files") or line.startswith("GIT binary patch"):
                cur[1] = cur[2] = None
        elif cur[1] is not None and line.startswith("+"):
            cur[1] += 1
        elif cur[2] is not None and line.startswith("-"):
            cur[2] += 1
    return [tuple(r) for r in rows]


def size_features(rows) -> dict:
    files = [p for p, _, _ in rows]
    text = [(a, d) for _, a, d in rows if a is not None]
    churn = [a + d for a, d in text if a + d > 0]
    n, total = len(churn), sum(churn)
    entropy = (-sum(c / total * math.log2(c / total) for c in churn) / math.log2(n)) if n > 1 else 0.0
    return {"ns": len({subsystem(p) for p in files}), "nd": len({directory(p) for p in files}),
            "nf": len(files), "entropy": entropy,
            "la": sum(a for a, _ in text), "ld": sum(d for _, d in text)}


# ======================================================================= history
class History:
    """The default branch's non-merge commits, indexed by file and by author.
    Commit numbers follow the committer date, so a prefix of an index array = earlier commits."""

    def __init__(self, git: Git):
        out = git.run("log", "HEAD", "--no-merges", "--no-renames", "--name-only",
                      "--format=%x01%H%x00%aN%x00%ct")
        commits = []
        for block in out.split("\x01")[1:]:
            head, _, rest = block.partition("\n")
            _, author, ct = head.split("\x00")
            commits.append((int(ct), author, [l for l in rest.split("\n") if l]))
        commits.sort(key=lambda c: c[0])
        self.n_commits = len(commits)
        self.ct = np.array([c[0] for c in commits], dtype=np.int64)
        self.author_id = {a: i for i, a in enumerate(sorted({c[1] for c in commits}))}
        self.c_author = np.array([self.author_id[c[1]] for c in commits], dtype=np.int64)
        by_file, by_author, by_author_sub = defaultdict(list), defaultdict(list), defaultdict(list)
        for i, (_, author, files) in enumerate(commits):
            aid = self.author_id[author]
            by_author[aid].append(i)
            for s in {subsystem(f) for f in files}:
                by_author_sub[(aid, s)].append(i)
            for f in files:
                by_file[f].append(i)
        as_arr = lambda d: {k: np.array(v, dtype=np.int64) for k, v in d.items()}
        self.by_file, self.by_author, self.by_author_sub = as_arr(by_file), as_arr(by_author), as_arr(by_author_sub)

    def _before(self, idx: np.ndarray, t: float) -> np.ndarray:
        return idx[:np.searchsorted(self.ct[idx], t, side="left")]

    def history(self, files, t: float) -> dict:
        prior = [self._before(self.by_file[f], t) for f in files if f in self.by_file]
        prior = [p for p in prior if len(p)]
        if not prior:
            return {"ndev": 0, "age": 0.0, "nuc": 0}
        last = [int(p[-1]) for p in prior]
        return {"ndev": int(len(np.unique(self.c_author[np.concatenate(prior)]))),
                "age": float(np.mean([(t - self.ct[i]) / DAY for i in last])),
                "nuc": len(set(last))}

    def experience(self, author: str, subsystems, t: float) -> dict:
        aid = self.author_id.get(author)
        if aid is None:                       # first commit of this developer
            return {"exp": 0, "rexp": 0.0, "sexp": 0}
        prior = self._before(self.by_author[aid], t)
        years = np.floor((t - self.ct[prior]) / YEAR)
        subs = [self._before(self.by_author_sub[(aid, s)], t) for s in subsystems if (aid, s) in self.by_author_sub]
        return {"exp": int(len(prior)), "rexp": float(np.sum(1.0 / (years + 1))),
                "sexp": int(len(np.unique(np.concatenate(subs)))) if subs else 0}


# ======================================================================= build
def load_records(project: str) -> list[dict]:
    recs = []
    with open(config.PROCESSED_DIR / f"{project}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("exclude_reason"):
                continue
            p = r["inputs"].get("patch") or {}
            s = r["inputs"].get("repo_snapshot") or {}
            recs.append({"key": r["key"], "t": ts(r["t_star"]), "base": s.get("base_sha"), "head": s.get("head_sha"),
                         "diff": p.get("diff") or "", "text": f"{p.get('title') or ''}\n{p.get('body') or ''}"})
    return recs


def build(project: str, git_exe: str, repos: Path, workers: int) -> Path:
    t0 = time.time()
    repo = repos / f"{project}.git"
    if not repo.exists():
        raise FileNotFoundError(repo)
    git = Git(git_exe, repo)
    recs = load_records(project)
    present = git.present({x for r in recs for x in (r["base"], r["head"])})
    authors = git.authors({r["head"] for r in recs if r["head"] in present})
    log.info("%s: %d instances; loading history ...", project, len(recs))
    hist = History(git)
    log.info("%s: %d commits on HEAD (%.0fs)", project, hist.n_commits, time.time() - t0)
    blobs = Blobs(git_exe, repo)

    def one(r: dict) -> dict:
        base_ok, head_ok = r["base"] in present, r["head"] in present
        row = dict.fromkeys(COLUMNS, np.nan)
        row.update(key=r["key"], fix=is_fix(r["text"]), base_found=base_ok, head_found=head_ok,
                   author=authors.get(r["head"]) if head_ok else None)
        if base_ok and head_ok:
            rows, row["size_source"] = git.numstat(r["base"], r["head"]), "git"
        elif r["diff"]:
            rows, row["size_source"] = numstat_from_diff(r["diff"]), "jsonl"
        else:
            rows = []
        if not rows:
            row["size_source"] = "none"
            return row
        row.update(size_features(rows))
        files = [p for p, _, _ in rows]
        if base_ok:
            row["lt"] = sum(blobs.lines(r["base"], p) for p, a, _ in rows if a is not None)
        row.update(hist.history(files, r["t"]))
        if row["author"] is not None:
            row.update(hist.experience(row["author"], {subsystem(p) for p in files}, r["t"]))
        return row

    out = []
    with ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(one, recs), 1):
            out.append(row)
            if i % 2000 == 0:
                log.info("%s: %d/%d (%.0fs)", project, i, len(recs), time.time() - t0)
    blobs.close()

    df = pd.DataFrame(out, columns=COLUMNS)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    path = FEAT_DIR / f"b3_{project}.csv"
    df.to_csv(path, index=False)
    log.info("%s: wrote %s in %.0fs | size_source %s | base missing %d | head missing %d | fix=1: %.1f%%",
             project, path.name, time.time() - t0, dict(Counter(df["size_source"])),
             int((~df["base_found"].astype(bool)).sum()), int((~df["head_found"].astype(bool)).sum()),
             100 * df["fix"].mean())
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projects", nargs="+", help=f"'all' or any of {PROJECTS}")
    ap.add_argument("--repos", type=Path, default=DEFAULT_REPOS, help="folder with the bare clones <project>.git")
    ap.add_argument("--git", default=DEFAULT_GIT, help="git executable (default: the one on PATH)")
    ap.add_argument("--workers", type=int, default=8, help="parallel git diff calls")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for project in (PROJECTS if args.projects == ["all"] else args.projects):
        build(project, args.git, args.repos, args.workers)


if __name__ == "__main__":
    main()
