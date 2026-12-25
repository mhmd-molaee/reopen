"""Does retrieval find the code that mattered?

For a reopened bug, the commits that land after the reopen and mention the
issue often touch files the first patch did not. Those files are what an
ideal retriever would have shown, so we use them as ground truth.

    python -m context.retrieval_eval truth hbase --split val      -> data/context/retrieval_eval/<p>_truth.jsonl
    python -m context.retrieval_eval score hbase --contexts data/context/hbase.jsonl
    python -m context.retrieval_eval compare spark --contexts data/context/retrieval_eval/contexts_spark.jsonl --n 10
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime

from reopen_data import config, repos
from .build import load, split
from .chunks import language
from .retrieve import TEST_PATH

EVAL_DIR = config.DATA_DIR / "context" / "retrieval_eval"


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def followups(project, r: dict) -> list[dict]:
    reopened = min(_ts(x["time"]) for x in r["label"]["reopens"] if not x.get("admin_hints"))
    if project.name == "vscode":
        commits = repos.find_commits_mentioning_issue(project, int(r["key"].lstrip("#")))
    else:
        commits = [c for c in repos.find_commits(project, r["key"]) if c["on_default_branch"]]
    return [c for c in commits if _ts(c["committed_at"]) > reopened]


def truth(project_name: str, split_name: str):
    project = config.PROJECTS[project_name]
    rows = [r for r in split(load(project_name), split_name) if r["label"]["reopened"]]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / f"{project_name}_{split_name}_truth.jsonl"
    n_with = 0
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            patch = r["inputs"]["patch"]
            first = set(patch.get("files") or [])
            base = patch["base_sha"]
            at_base = set(repos.git(project, "ls-tree", "-r", "--name-only", base, check=False).splitlines())
            missed = Counter()
            commits = followups(project, r)
            for c in commits:
                for path in repos.git(project, "show", "--format=", "--name-only", c["sha"], check=False).splitlines():
                    if path and path not in first and path in at_base and language(path):
                        missed[path] += 1
            n_with += bool(missed)
            f.write(json.dumps({"key": r["key"], "n_followups": len(commits),
                                "missed": sorted(missed), "missed_tests": [p for p in missed if TEST_PATH.search(p)]}) + "\n")
    print(f"{project_name} {split_name}: {len(rows)} reopened, {n_with} with follow-up files that existed at base -> {out}")


def ground_truth(project_name: str, split_name: str = "*", max_files: int = 20) -> dict[str, set]:
    """Bugs with follow-up files. More than max_files is a merge or a refactor
    (or '#69' matching an unrelated commit), not a missed dependency."""
    gt = {}
    for f in EVAL_DIR.glob(f"{project_name}_{split_name}_truth.jsonl"):
        for l in open(f, encoding="utf-8"):
            t = json.loads(l)
            if 0 < len(t["missed"]) <= max_files:
                gt[t["key"]] = set(t["missed"])
    return gt


def score(project_name: str, split_name: str, contexts: str):
    gt = ground_truth(project_name)
    rows = []
    for l in open(contexts, encoding="utf-8"):
        c = json.loads(l)
        if c["key"] not in gt:
            continue
        want = gt[c["key"]]
        found = {"context": {r["path"] for r in c["retrieved"]}}
        for ch, hits in c["candidates"].items():
            found[ch] = {h[0] for h in hits}
        found["any_candidate"] = set().union(*(found[ch] for ch in c["candidates"]))
        rows.append({k: len(want & v) / len(want) for k, v in found.items()})
    if not rows:
        print("no overlap between contexts and ground truth")
        return
    print(f"{project_name} {split_name}: {len(rows)} bugs with ground truth; mean file recall")
    for k in rows[0]:
        hit = sum(1 for r in rows if r[k] > 0)
        print(f"  {k:14s} recall {sum(r[k] for r in rows) / len(rows):.2f}   any hit in {hit}/{len(rows)} bugs")


def compare(project_name: str, contexts: str, n: int):
    """Fast retrieval (as built) against exhaustive BM25 and uncapped structural search."""
    import random
    from . import retrieve
    from .clean import clean_bug
    from .patch import delta, process_patch
    gt = ground_truth(project_name)
    ctxs = {json.loads(l)["key"]: json.loads(l) for l in open(contexts, encoding="utf-8")}
    records = {r["key"]: r for r in load(project_name)}
    keys = sorted(k for k in ctxs if k in gt)
    random.Random(0).shuffle(keys)
    rows = []
    for key in keys[:n]:
        r, c = records[key], ctxs[key]
        cleaned, patch = clean_bug(r), r["inputs"]["patch"]
        pp = process_patch(patch)
        changed = {p for f in pp["files"] for p in (f.old_path, f.new_path) if p}
        repo = retrieve.Repo(project_name, patch["base_sha"], changed)
        full = [(h.path, h.start) for h in retrieve.bm25_full(repo, retrieve.query_text(cleaned["bug"], cleaned["frames"]))]
        fast = [(h[0], h[1]) for h in c["candidates"]["bm25"]]
        caps = retrieve.MAX_SYMBOLS, retrieve.MAX_PER_SYMBOL, retrieve.MAX_GREP_FILES
        retrieve.MAX_SYMBOLS, retrieve.MAX_PER_SYMBOL, retrieve.MAX_GREP_FILES = 100, 100, 5000
        wide = retrieve.structural(repo, delta(project_name, patch, pp["files"]), pp["files"], cleaned["frames"])
        retrieve.MAX_SYMBOLS, retrieve.MAX_PER_SYMBOL, retrieve.MAX_GREP_FILES = caps
        want = gt[key]
        rows.append({
            "key": key,
            "bm25_overlap@50": len(set(fast) & set(full)) / max(1, len(full)),
            "bm25_fast_recall": len(want & {p for p, _ in fast}) / len(want),
            "bm25_full_recall": len(want & {p for p, _ in full}) / len(want),
            "struct_fast_recall": len(want & {h[0] for h in c["candidates"]["structural"]}) / len(want),
            "struct_wide_recall": len(want & {h.path for h in wide}) / len(want),
            "struct_fast_n": len(c["candidates"]["structural"]), "struct_wide_n": len(wide),
        })
        print(json.dumps(rows[-1]), flush=True)
    print(f"{project_name}: {len(rows)} bugs")
    for k in rows[0]:
        if k != "key":
            print(f"  {k:20s} mean {sum(r[k] for r in rows) / len(rows):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["truth", "score", "compare"])
    ap.add_argument("project")
    ap.add_argument("--split", default="val")
    ap.add_argument("--contexts")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "truth":
        truth(a.project, a.split)
    elif a.cmd == "compare":
        compare(a.project, a.contexts, a.n)
    else:
        score(a.project, a.split, a.contexts)


if __name__ == "__main__":
    main()
