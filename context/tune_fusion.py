"""Replay fusion on saved candidates with different settings and score file recall.
Training bugs only: validation and test stay untouched.

    python -m context.tune_fusion hadoop hbase cassandra spark vscode

Uses data/context/retrieval_eval/contexts_<p>.jsonl and the truth files.
"""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
from collections import Counter

from reopen_data import config
from . import tokens
from .build import BUDGET, load
from .retrieve import Hit, _overlaps, boilerplate
from .retrieval_eval import EVAL_DIR, ground_truth

_text: dict = {}


def text(project, rev, path, start, end):
    key = (rev, path)
    if key not in _text:
        r = subprocess.run(["git", "--git-dir", str(config.REPOS_DIR / f"{project}.git"), "show", f"{rev}:{path}"],
                           capture_output=True)
        _text[key] = r.stdout.decode("utf-8", "replace").split("\n")
    return "\n".join(_text[key][start - 1:end])


def hits(project, rev, rows, channel):
    out = []
    for row in rows:
        path, start, end = row[:3]
        t = text(project, rev, path, start, end)
        out.append(Hit(path, start, end, "", str(row[3]), channel, t, tokens=tokens.count(f"{path} ({row[3]})\n" + tokens.numbered(t, start))))
    return out


def fuse(struct, lex, sem, budget, quota, k=60, w_dense=1.0, per_file=99):
    taken, used, files = [], 0, Counter()

    def take(h, limit):
        nonlocal used
        if used + h.tokens > limit or _overlaps(h, taken) or boilerplate(h.text) or files[h.path] >= per_file:
            return
        taken.append(h)
        used += h.tokens
        files[h.path] += 1

    for h in struct:
        take(h, quota)
    rrf, best = {}, {}
    for ranked, w in ((lex, 1.0), (sem, w_dense)):
        for rank, h in enumerate(ranked):
            key = (h.path, h.start)
            rrf[key] = rrf.get(key, 0) + w / (k + rank + 1)
            best.setdefault(key, h)
    for key in sorted(rrf, key=lambda x: -rrf[x]):
        take(best[key], budget)
    return taken


def main():
    budget, quota = tokens.budget(BUDGET["retrieved"]), tokens.budget(BUDGET["structural"])
    cases = []
    for project in sys.argv[1:]:
        gt = ground_truth(project, "train")
        revs = {r["key"]: r["inputs"]["patch"]["base_sha"] for r in load(project)}
        for l in open(EVAL_DIR / f"contexts_{project}.jsonl", encoding="utf-8"):
            c = json.loads(l)
            if c["key"] not in gt:
                continue
            rev, cand = revs[c["key"]], c["candidates"]
            cases.append((project, gt[c["key"]], hits(project, rev, cand["structural"], "structural"),
                          hits(project, rev, cand["bm25"], "bm25"), hits(project, rev, cand["dense"], "dense")))
        print(project, sum(1 for x in cases if x[0] == project), "bugs", flush=True)

    grid = itertools.product([0, quota // 2, quota, budget], [10, 60], [0.0, 0.5, 1.0, 2.0], [1, 2, 99])
    results = []
    for q, k, w, pf in grid:
        per = Counter(), Counter()
        for project, want, s, b, d in cases:
            got = {h.path for h in fuse(s, b, d, budget, q, k, w, pf)}
            per[0][project] += len(want & got) / len(want)
            per[1][project] += 1
        macro = sum(per[0][p] / per[1][p] for p in per[1]) / len(per[1])
        results.append((macro, q, k, w, pf, {p: round(per[0][p] / per[1][p], 2) for p in per[1]}))
    results.sort(key=lambda r: -r[0])
    print("macro  quota  k  w_dense  per_file  per project")
    for r in results[:15]:
        print(f"{r[0]:.3f}  {r[1]:5d} {r[2]:3d}  {r[3]:4.1f}  {r[4]:3d}  {r[5]}")
    cur = next(r for r in results if (r[1], r[2], r[3], r[4]) == (quota, 60, 1.0, 99))
    print("current", f"{cur[0]:.3f}", cur[5])


if __name__ == "__main__":
    main()
