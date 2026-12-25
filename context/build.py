"""Build the LLM context for each instance.

    python -m context.build hbase --split val
    python -m context.build vscode --split test --keys keys.txt --limit 100
    python -m context.build hadoop --keys keys.txt --index none

--index auto  use data/context/index, first indexing whatever the selected bugs need
              that is missing (default; nothing to do with the downloaded index)
--index none  no index: BM25 counts every chunk on the spot (same results, minutes
              per bug) and dense search only sees files near the patch (approximate)

Output: data/context/<project>.jsonl, one JSON per bug (see render.py for the
prompt text). Resumable: keys already in the output are skipped.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from reopen_data import config
from reopen_data.build import POST_SPLIT_EXCLUDE
from . import tokens
from .clean import clean_bug, clean_patch_text
from .patch import delta, process_patch, file_kind
from .retrieve import (Repo, TEST_PATH, bm25, bm25_full, dense, dense_pool, fuse, neighbors, query_text,
                       structural)

OUT_DIR = config.DATA_DIR / "context"
BUDGET = {"bug": 5000, "review": 3000, "patch": 9000, "retrieved": 15000, "structural": 8000}
SHORT_CONFIG = 60     # changed lines
SOURCE_CUT = "(the diff was truncated by the source)"

log = logging.getLogger("build")


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def mislinked(r: dict) -> bool:
    """Commit linked by '#N' that cannot be the fix: older than the issue, or
    more than 180 days away from its closure (e.g. VS Code #100 -> a 2022 commit)."""
    p = r["inputs"]["patch"]
    if p.get("kind") != "commit" or not p.get("created_at"):
        return False
    fix, closed = _ts(p["created_at"]), r["label"].get("closure_time")
    return fix < _ts(r["inputs"]["created"]) or (closed is not None and abs((fix - _ts(closed)).days) > 180)


def load(project: str) -> list[dict]:
    """Usable instances sorted by t*, plus those excluded after the split
    (build.POST_SPLIT_EXCLUDE), which `split` uses to place the boundaries and then drops."""
    rows = []
    with open(config.PROCESSED_DIR / f"{project}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("exclude_reason") in POST_SPLIT_EXCLUDE or (
                    not r.get("exclude_reason") and not (project == "vscode" and mislinked(r))):
                rows.append(r)
    return sorted(rows, key=lambda r: r["t_star"])


def split(rows: list[dict], name: str) -> list[dict]:
    """Temporal 60/20/20 split, per project. Rows excluded after the split count for the
    boundaries and are then dropped, so excluding them moves no other instance."""
    a, b = int(len(rows) * 0.6), int(len(rows) * 0.8)
    part = {"train": rows[:a], "val": rows[a:b], "test": rows[b:], "all": rows}[name]
    return [r for r in part if not r.get("exclude_reason")]


def fit_bug(cleaned: dict, budget: int) -> tuple[dict, list]:
    bug = dict(cleaned["bug"])
    bug["description"] = tokens.trim(bug["description"], budget // 2, tail=200)
    left = budget - tokens.count(bug["summary"]) - tokens.count(bug["description"])
    comments, omitted = [], 0
    for c in cleaned["comments"]:
        body = tokens.trim(c["body"], 800, tail=100)
        n = tokens.count(body)
        if n > left:
            omitted += 1
            continue
        comments.append({**c, "body": body})
        left -= n
    if omitted:
        comments.append({"author": "", "created": "", "body": f"[{omitted} more comments omitted]"})
    return bug, comments


def fit_review(items: list[dict], budget: int) -> list[dict]:
    """The fix PR's discussion, oldest first, until the budget is spent."""
    out, left, omitted = [], budget, 0
    for x in items:
        body = tokens.trim(x["body"], 400, tail=60) if x["body"] else ""
        n = tokens.count(body) + 8
        if n > left:
            omitted += 1
            continue
        out.append({**x, "body": body})
        left -= n
    if omitted:
        out.append({"author": "", "created": "", "kind": "", "where": None,
                    "body": f"[{omitted} more review comments omitted]"})
    return out


def shown(f) -> str:
    """A file's hunks as the predictor shows them (numbered lines), for counting."""
    path = f.new_path or f.old_path
    return "\n".join(f"{path}\n" + tokens.numbered("\n".join(h["lines"]), h["new"], ":") for h in f.hunks)


def fit_patch(pp: dict, budget: int) -> tuple[str, list[str]]:
    def order(f):
        """Short build and configuration changes first: they cost little and a wrong one breaks the
        whole build. Then code, tests, long configuration files and documentation, the largest first."""
        kind, size = file_kind(f), f.added + f.removed
        if kind == "config":
            return (0 if size <= SHORT_CONFIG else 3, -size)
        return (4 if kind == "docs" else 2 if TEST_PATH.search(f.path) else 1, -size)
    parts, summarized, left, code_shown = [], list(pp["summarized"]), budget, False
    for f in sorted(pp["shown"], key=order):
        text = f.text()
        n = tokens.count(shown(f))
        if n <= left:
            parts.append(text)
            left -= n
            code_shown |= order(f)[0] > 0
        elif not code_shown and left > 0:      # the main file: part of it is better than only its name
            head, _, marker = tokens.trim(text, left * tokens.count(text) // n, tail=0).rpartition("\n")
            parts.append(head.rpartition("\n")[0] + "\n" + marker)      # the last line kept is cut in the middle
            left, code_shown = 0, True
        else:
            summarized.append(f"{f.path}: diff omitted for space, +{f.added} -{f.removed} lines")
    if pp["truncated"]:
        summarized.append(SOURCE_CUT)
    return "\n".join(parts), summarized


def build_one(r: dict, index: str = "auto") -> dict:
    project, patch = r["project"], r["inputs"]["patch"]
    t = time.time()
    cleaned = clean_bug(r)
    pp = process_patch(patch)
    d = delta(project, patch, pp["files"])
    bug, comments = fit_bug(cleaned, tokens.budget(BUDGET["bug"]))
    review = fit_review(cleaned["review"], tokens.budget(BUDGET["review"]))
    diff, summarized = fit_patch(pp, tokens.budget(BUDGET["patch"]))
    mask, ids = cleaned["masker"], cleaned["ids"]

    changed = {p for f in pp["files"] for p in (f.old_path, f.new_path) if p}
    repo = Repo(project, patch["base_sha"], changed)
    query = query_text(cleaned["bug"], cleaned["frames"])
    struct = structural(repo, d, pp["files"], cleaned["frames"]) if repo.rev else []
    if not repo.rev:            # no base commit, so no repository state to retrieve from
        lex, sem, coverage = [], [], 0.0
    elif index == "none":
        lex = bm25_full(repo, query)
        pool = [h.path for h in struct] + [h.path for h in lex] + neighbors(repo)
        sem, coverage = dense_pool(repo, query, pool), 0.0
    else:
        n_files = repo.git("ls-tree", "-r", "--name-only", repo.rev).count("\n")
        lex = bm25(repo, query, n_files)
        sem, coverage = dense(repo, query)
    picked = fuse(struct, lex, sem, tokens.budget(BUDGET["retrieved"]), tokens.budget(BUDGET["structural"]))

    return {
        "key": r["key"], "project": project, "t_star": r["t_star"], "fix_kind": r.get("fix_kind"),
        "bug": bug, "comments": comments, "review": review, "prior_prs": cleaned["prior_prs"],
        "patch": {"kind": patch.get("kind"), "title": clean_patch_text(patch.get("title"), mask, ids),
                  "body": tokens.trim(clean_patch_text(patch.get("body"), mask, ids), 1000),
                  "diff": ids.code(diff), "summarized": summarized},
        "delta": d,
        "retrieved": [{"path": h.path, "lines": [h.start, h.end], "symbol": h.symbol, "channel": h.channel,
                       "why": h.why, "tokens": h.tokens, "text": ids.code(h.text)} for h in picked],
        "candidates": {"structural": [[h.path, h.start, h.end, h.why] for h in struct],
                       "bm25": [[h.path, h.start, h.end, round(h.score, 3)] for h in lex],
                       "dense": [[h.path, h.start, h.end, round(h.score, 4)] for h in sem]},
        "stats": {"n_bot_comments": cleaned["n_bot_comments"], "n_review_bot_items": cleaned["n_review_bot_items"],
                  "dense_coverage": round(coverage, 3),
                  "tokens": {"bug": tokens.count(bug["description"]) + sum(tokens.count(c["body"]) for c in comments),
                             "patch": tokens.count(diff), "retrieved": sum(h.tokens for h in picked)},
                  "seconds": round(time.time() - t, 1)},
    }


def index_revisions(project: str, revs: list[str]):
    from multiprocessing import Pool
    from . import embed, lexical
    with Pool(4) as pool:
        embed.index_project(project, embed.Embedder(), pool, revs)
        lexical.index_project(project, pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    ap.add_argument("--keys", help="file with one issue key per line, or a CSV whose first column is the key")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--index", default="auto", choices=["auto", "none"])
    ap.add_argument("--patch-budget", type=int, default=BUDGET["patch"],
                    help=f"tokens for the diff (default {BUDGET['patch']}); larger patches are cut")
    a = ap.parse_args()
    BUDGET["patch"] = a.patch_budget
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rows = split(load(a.project), a.split)
    if a.keys:
        keys = {line.split(",")[0].strip() for line in Path(a.keys).read_text(encoding="utf-8").split("\n")}
        rows = [r for r in rows if r["key"] in keys]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / (a.out or f"{a.project}.jsonl")
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["key"] for l in f}
    todo = [r for r in rows if r["key"] not in done][:a.limit]
    log.info("%s: %d to build (%d already done)", a.project, len(todo), len(done))
    if a.index == "auto" and todo:
        index_revisions(a.project, sorted({r["inputs"]["patch"]["base_sha"] for r in todo} - {None}))
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            try:
                ctx = build_one(r, a.index)
            except Exception:
                log.exception("%s failed", r["key"])
                continue
            f.write(json.dumps(ctx) + "\n")
            f.flush()
            if i % 10 == 0:
                log.info("%s %d/%d %.1fs", r["key"], i + 1, len(todo), ctx["stats"]["seconds"])


if __name__ == "__main__":
    main()
