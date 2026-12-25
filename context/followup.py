"""Second retrieval pass: fetch the code the first verdict said it could not see.

    python -m context.followup hbase --contexts data/context/hbase_val_merge2.jsonl \
        --results results/predictor/hbase_val_rag_luna_merge2.jsonl --out data/context/hbase_val_merge3.jsonl

When the predictor marks a condition unclear or its evidence insufficient, it names what is missing
(`missing_evidence`, the unclear conditions' `unhandled_part`): the implementation of a symbol, how a
caller behaves, or a changed file whose diff was omitted for space. This pass looks those names up at
the commit the patch was written against and adds what it finds:
  * definitions of the named symbols (files the patch did not change come first) -> `retrieved`,
    channel "requested";
  * the diff of a changed file that was omitted for space and is named -> appended to the patch;
  * the functions the patch changes, whole, as they were before the patch: "the surrounding code
    of the shown hunk" (channel "requested", why "enclosing function");
  * a search with the request itself as the query (BM25 and dense, as in the first pass), for
    requests that name no symbol ("the backing command's implementation").
Only the t* context and the model's own first answer are used, so nothing after t* enters.

Output: the context file with the additions, for every instance that got any (`followup` field lists
them); `--keys-out` writes those keys, the instances the predictor runs on again.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import tokens
from .clean import clean_bug
from .patch import _changed_lines, _innermost, parse_diff
from .retrieve import CODE_GLOBS, Hit, Repo, _as_hit, _overlaps, bm25, dense

BUDGET = 6000                 # tokens added to the repository context
PATCH_BUDGET = 4000           # tokens of omitted diffs put back
MAX_SYMBOLS = 10
MAX_PER_SYMBOL = 2
MAX_FILES = 300               # files containing a name that are parsed for its definition
ENCLOSING_BUDGET = 3000       # of BUDGET: the changed functions, whole
MAX_ENCLOSING_LINES = 200
QUERY_HITS = 3                # snippets from the search with the request as query

# `code`, Owner.member, CamelCase types, lowerCamel members, snake_case names, file paths
CODE_SPAN = re.compile(r"`([^`\n]{2,80})`")
DOTTED = re.compile(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?:\(\))?")
CAMEL = re.compile(r"\b(?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*\b|\bI[A-Z][a-z]\w*\b")
LOWER_CAMEL = re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]*)+\b")
SNAKE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
PATH = re.compile(r"\b[\w./-]+\.(?:java|scala|py|ts|js|tsx|jsx|go|rs|c|h|cc|cpp|xml|sh|json|yml|yaml|gradle|sbt|jamon|jsp)\b")
FILE_EXT = re.compile(r"\.(?:java|scala|py|ts|js|tsx|jsx|go|rs|c|h|cc|cpp)$")
OMITTED = re.compile(r"^(.+?): diff omitted for space")
STOP = {"JavaScript", "TypeScript", "GitHub", "NullPointerException", "IllegalArgumentException",
        "IllegalStateException", "RuntimeException", "IOException", "HashMap", "ArrayList", "String"}


def wanted(verdict: dict) -> str:
    parts = [verdict.get("missing_evidence") or ""]
    parts += [c.get("unhandled_part") or "" for c in verdict.get("conditions", []) if c.get("addressed") == "unclear"]
    return "\n".join(p for p in parts if p)


def needs_followup(verdict: dict) -> bool:
    return verdict.get("evidence_status") == "insufficient" or \
        any(c.get("addressed") == "unclear" for c in verdict.get("conditions", []))


def names(text: str) -> tuple[list[str], list[str]]:
    """(symbols, paths) named in `text`, in order of appearance."""
    paths = list(dict.fromkeys(PATH.findall(text)))
    spans = " ".join(CODE_SPAN.findall(text))
    found = []
    for rx in (DOTTED, CAMEL, LOWER_CAMEL, SNAKE):
        for m in rx.finditer(spans + "\n" + text):
            s = m.group(1) if rx is DOTTED else m.group(0)
            if any(s in p or p.endswith(s) for p in paths) or FILE_EXT.search(s):
                continue
            found.append(s)
    out = []
    for s in found:
        last = s.split(".")[-1]
        if len(last) < 4 or last in STOP or s in out:
            continue
        if any(s != o and (o.endswith("." + s) or o.startswith(s + ".")) for o in found):
            continue    # Owner.member covers both the member and the owner
        out.append(s)
    return out[:MAX_SYMBOLS], paths


def _closeness(path: str, changed: set[str]) -> int:
    best = 0
    for c in changed:
        n = 0
        for a, b in zip(path.split("/"), c.split("/")):
            if a != b:
                break
            n += 1
        best = max(best, n)
    return best


def find_definitions(repo: Repo, symbol: str) -> list:
    """Definitions of `symbol` (Owner.member or a bare name) at the base commit, best first."""
    parts = symbol.split(".")
    member, owner = parts[-1], (parts[-2] if len(parts) > 1 else None)
    out = repo.git("grep", "-I", "-l", "-w", "-F", member, repo.rev, "--", *CODE_GLOBS)
    files = [l[len(repo.rev) + 1:] for l in out.split("\n") if l][:5000]

    def file_rank(p):
        stem = p.rsplit("/", 1)[-1].split(".")[0]
        return (-(owner is not None and stem.lower() == owner.lower().lstrip("i")),
                -(owner is not None and stem.lower() == owner.lower()),
                -(stem.lower() == member.lower()), p in repo.changed, -_closeness(p, repo.changed))
    hits = []
    for p in sorted(files, key=file_rank)[:MAX_FILES]:
        for d in repo.defs(p):
            segs = d.symbol.split(".")
            if segs[-1] != member or (owner and owner not in segs[:-1] and
                                      p.rsplit("/", 1)[-1].split(".")[0] not in (owner, owner.lstrip("I"))):
                continue
            hits.append((file_rank(p), d.kind != "func", p, d))
        if len(hits) >= 8:
            break
    hits.sort(key=lambda h: (h[0], h[1]))
    return [(p, d) for _, _, p, d in hits]


def near(a: str, b: str) -> bool:
    """Directories `a` and `b` are the same, or one is directly inside the other."""
    if a == b:
        return True
    hi, lo = (a, b) if len(a) < len(b) else (b, a)
    return lo.startswith(hi + "/") and lo.count("/") - hi.count("/") == 1


def enclosing(repo: Repo, files: list) -> list:
    """(path, definition) of each function a hunk changes, at the base commit, innermost, in diff order.
    Added lines count by the base line they were inserted at."""
    out = []
    for f in files:
        if not f.old_path or not FILE_EXT.search(f.old_path):
            continue
        old, _ = _changed_lines(f)
        old |= {h["old"] for h in f.hunks}
        defs = [d for d in repo.defs(f.old_path) if d.kind == "func"]
        seen = set()
        for line in sorted(old):
            d = _innermost(defs, line)
            if d and d.end - d.start <= MAX_ENCLOSING_LINES and (d.start, d.end) not in seen:
                seen.add((d.start, d.end))
                out.append((f.old_path, d))
    return out


def omitted_diffs(record: dict, ctx: dict, paths: list[str], text: str) -> tuple[str, list[str], list[str]]:
    """Diffs of changed files that were omitted for space and are named in the request."""
    omitted = {m.group(1): s for s in ctx["patch"]["summarized"] if (m := OMITTED.match(s))}
    if not omitted:
        return "", [], []
    named = [p for p in omitted if p in paths or p.rsplit("/", 1)[-1] in text]
    files = {f.path: f for f in parse_diff(record["inputs"]["patch"].get("diff") or "")}
    parts, used, left = [], [], tokens.budget(PATCH_BUDGET)
    for p in named:
        f = files.get(p)
        if f is None:
            continue
        t = f.text()
        n = tokens.count(t)
        if n > left:
            continue
        parts.append(t)
        used.append(p)
        left -= n
    return "\n".join(parts), used, [omitted[p] for p in used]


def followup(ctx: dict, record: dict, verdict: dict) -> dict | None:
    """The context with the requested material added, or None when nothing was found."""
    text = wanted(verdict)
    if not text.strip():
        return None
    symbols, paths = names(text)
    ids = clean_bug(record)["ids"]
    patch = record["inputs"]["patch"]
    changed = {f.path for f in parse_diff(patch.get("diff") or "")}
    added_diff, diff_files, gone = omitted_diffs(record, ctx, paths, text)

    picked, left = [], tokens.budget(BUDGET)
    have = [Hit(r["path"], r["lines"][0], r["lines"][1], r["symbol"], r["why"], r["channel"]) for r in ctx["retrieved"]]
    if patch.get("base_sha"):
        repo = Repo(record["project"], patch["base_sha"], changed)

        def take(h, cap=None):
            nonlocal left
            h.tokens = tokens.count(h.text)
            if h.tokens > left or (cap is not None and h.tokens > cap) or _overlaps(h, have + picked):
                return False
            picked.append(h)
            left -= h.tokens
            return True
        for s in symbols:
            n = 0
            for p, d in find_definitions(repo, s):
                n += take(_as_hit(repo, d, p, f"requested by the first pass: {s}", channel="requested"))
                if n >= MAX_PER_SYMBOL:
                    break
        enc_left = min(left, tokens.budget(ENCLOSING_BUDGET))
        for p, d in enclosing(repo, parse_diff(patch.get("diff") or "")):
            before = left
            if take(_as_hit(repo, d, p, "enclosing function of a changed hunk, before the patch", channel="requested"),
                    cap=enc_left):
                enc_left -= before - left
        n_files = repo.git("ls-tree", "-r", "--name-only", repo.rev).count("\n")
        lex = bm25(repo, text, n_files, top=10)
        sem, _ = dense(repo, text, top=10)
        n = 0
        dirs = {c.rsplit("/", 1)[0] for c in changed if "/" in c}
        for h in [x for pair in zip(sem, lex) for x in pair]:      # alternate the two rankings
            d = h.path.rsplit("/", 1)[0]
            if h.path in changed or not any(near(d, x) for x in dirs):
                continue    # a hit far from the patch is mostly noise
            h.why, h.channel = "found with the first pass's request as the query", "requested"
            n += take(h)
            if n >= QUERY_HITS:
                break
    if not picked and not added_diff:
        return None
    out = json.loads(json.dumps(ctx))
    if added_diff:
        out["patch"]["diff"] = out["patch"]["diff"].rstrip("\n") + "\n" + ids.code(added_diff)
        out["patch"]["summarized"] = [s for s in out["patch"]["summarized"] if s not in gone]
    out["retrieved"] += [{"path": h.path, "lines": [h.start, h.end], "symbol": h.symbol, "channel": h.channel,
                          "why": h.why, "tokens": h.tokens, "text": ids.code(h.text)} for h in picked]
    out["followup"] = {"symbols": symbols, "paths": paths, "added": [f"{h.path}:{h.symbol}" for h in picked],
                       "diffs_restored": diff_files}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--results", required=True, help="the first pass: predictor results (jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys-out")
    a = ap.parse_args()
    from reopen_data import config
    records = {}
    for l in open(config.PROCESSED_DIR / f"{a.project}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        records[r["key"]] = r
    verdicts = {}
    for l in open(a.results, encoding="utf-8"):
        x = json.loads(l)
        if x.get("error") is None and x.get("verdict"):
            verdicts[x["instance_id"].split("-", 1)[1]] = x["verdict"]
    n_need = n_added = 0
    keys = []
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.contexts, encoding="utf-8"):
            ctx = json.loads(l)
            k = ctx["key"]
            v = verdicts.get(k.lstrip("#"))       # instance ids are <project>-<key without '#'>
            new = None
            if v and needs_followup(v) and not records[k]["exclude_reason"]:
                n_need += 1
                new = followup(ctx, records[k], v)
            if new:
                n_added += 1
                keys.append(k)
            fo.write(json.dumps(new or ctx, ensure_ascii=False) + "\n")
    if a.keys_out:
        Path(a.keys_out).write_text("\n".join(keys) + "\n", encoding="utf-8")
    print(f"{a.project}: {n_need} need a second look, {n_added} got new material -> {a.out}")


if __name__ == "__main__":
    main()
