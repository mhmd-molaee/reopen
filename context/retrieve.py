"""Stage 2: unmodified code related to the patch, from three channels.

structural  callers, tests, overrides/siblings, new callees, stack-trace frames
bm25        chunks sharing rare words with the bug report
dense       chunks close to the bug report in embedding space

Everything is read at the patch's base revision; files changed by the patch
are never returned (they are already in the diff).
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from reopen_data import config
from . import tokens
from .chunks import chunk_file, chunk_hash, definitions, language, parser, LANGS

CODE_GLOBS = [f"*{e}" for e in LANGS]
TEST_PATH = re.compile(r"(^|/)(test|tests|__tests__|src/test|testing)/|Test\w*\.\w+$|\w+Test(s|Case|Suite)?\.\w+$|[._-]test\.\w+$|_test\.\w+$|Spec\.scala$|Suite\.scala$")
COMMON = {"get", "set", "run", "call", "apply", "close", "open", "init", "main", "start", "stop", "create", "build",
          "toString", "equals", "hashCode", "size", "length", "value", "values", "of", "from", "add", "remove",
          "put", "read", "write", "update", "execute", "process", "handle", "load", "save", "next", "reset",
          "clear", "flush", "dispose", "render", "constructor", "setUp", "setup", "tearDown", "teardown", "test", "copy", "clone",
          "contains", "isEmpty", "getName", "getId", "name", "id", "compareTo", "iterator", "validate", "configure"}
STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in into is it its
just may might more most no not of on or our should so some such than that the their then there these they this to
too was we were what when where which while who why will with would you your also after before only other same
very each any all both few here out up down over under again further once using use used when issue bug fix
fixed problem error errors exception fails failed failure test tests should would like see seems get got""".split())

DECLARES = re.compile(r"declaration|definition|signature|function_item|method$")

MAX_GREP_FILES = 300
MAX_SYMBOLS = 12
MAX_PER_SYMBOL = 6
RRF_K = 60
DENSE_WEIGHT = 2.0  # tuned on training bugs (context/tune_fusion.py)


@dataclass
class Hit:
    path: str
    start: int
    end: int
    symbol: str
    why: str
    channel: str
    text: str = ""
    score: float = 0.0
    tokens: int = 0
    extra: dict = field(default_factory=dict)


def _lines(out: str) -> list[str]:
    """Output lines of git. Not splitlines(): old Java sources hold form feeds, which it would split on."""
    return [l for l in out.split("\n") if l]


class Repo:
    def __init__(self, project: str, rev: str, changed: set[str]):
        self.project, self.rev, self.changed = project, rev, changed
        self.git_dir = str(config.REPOS_DIR / f"{project}.git")
        self._src: dict[str, bytes | None] = {}
        self._defs: dict[str, list] = {}
        self._trees: dict = {}
        self.chunks = None
        self.unindexed: list[str] = []

    def git(self, *args) -> str:
        # bytes, not text=True: that decodes with the system code page on Windows and turns a lone CR into a line end
        r = subprocess.run(["git", "--git-dir", self.git_dir, "-c", "core.quotePath=false", *args], capture_output=True)
        return r.stdout.decode("utf-8", "replace")

    def grep(self, *args, files_only=False) -> list:
        out = self.git("grep", "-I", "-l" if files_only else "-n", *([] if files_only else ["--column"]),
                       *args, self.rev, "--", *CODE_GLOBS)
        res = []
        for line in _lines(out):
            line = line[len(self.rev) + 1:]
            if files_only:
                if line not in self.changed:
                    res.append(line)
                continue
            path, ln, col, _ = line.split(":", 3)
            if path not in self.changed:
                res.append((path, int(ln), int(col)))
        return res

    def grep_in(self, paths: list[str], *args) -> list:
        """Line matches restricted to `paths`, in the order of `paths`."""
        res = []
        for i in range(0, len(paths), 100):
            out = self.git("grep", "-I", "-n", "--column", *args, self.rev, "--", *paths[i:i + 100])
            for line in _lines(out):
                path, ln, col, _ = line[len(self.rev) + 1:].split(":", 3)
                res.append((path, int(ln), int(col)))
        order = {p: i for i, p in enumerate(paths)}
        return sorted(res, key=lambda h: (order.get(h[0], 1e9), h[1]))

    def source(self, path: str) -> bytes | None:
        if path not in self._src:
            r = subprocess.run(["git", "--git-dir", self.git_dir, "show", f"{self.rev}:{path}"], capture_output=True)
            self._src[path] = r.stdout if r.returncode == 0 else None
        return self._src[path]

    def defs(self, path: str) -> list:
        if path not in self._defs:
            src = self.source(path)
            self._defs[path] = definitions(path, src) if src else []
        return self._defs[path]

    def lines(self, path: str, start: int, end: int) -> str:
        src = self.source(path) or b""
        return "\n".join(src.decode(errors="replace").split("\n")[start - 1:end])

    def is_use(self, path: str, line: int, col: int) -> bool:
        """False when the name at this position is in a comment or a string literal, or is the
        name of a method being declared: an override is not a caller."""
        src = self.source(path)
        lang = language(path)
        if not src or not lang:
            return False
        if path not in self._trees:
            self._trees[path] = parser(lang).parse(src)
        node = self._trees[path].root_node.descendant_for_point_range((line - 1, col - 1), (line - 1, col - 1))
        if node is not None and node.parent is not None and DECLARES.search(node.parent.type) \
                and node.parent.child_by_field_name("name") == node:
            return False
        while node is not None:
            if "comment" in node.type or "string" in node.type:
                return False
            node = node.parent
        return True


def _enclosing(repo: Repo, path: str, line: int):
    best = None
    for d in repo.defs(path):
        if d.kind == "func" and d.start <= line <= d.end and (best is None or d.end - d.start < best.end - best.start):
            best = d
    return best


def _as_hit(repo, d, path, why, channel="structural", **extra) -> Hit:
    text = d.text if d.end - d.start < 120 else repo.lines(path, d.start, d.start + 119) + "\n    ..."
    return Hit(path, d.start, d.end, d.symbol, why, channel, text, extra=extra)


# ---------------------------------------------------------------- structural
def _usages(repo: Repo, sym: dict, limit: int) -> list[Hit]:
    parts = sym["symbol"].split(".")
    name, owner = parts[-1], (parts[-2] if len(parts) > 1 else None)
    if name == "?" or len(name) < 3:
        return []
    if TEST_PATH.search(sym["file"]) and not re.search(r"Util|Helper|Base|Abstract|Fixture|Mock", sym["file"]):
        return []                           # test methods are run by the framework, not called
    if re.search(r"\bprivate\b", sym.get("header", "")):
        return []                           # only callable from its own file, which is in the diff
    constructor = owner == name
    files = repo.grep("-w", "-F", name, files_only=True)
    if owner:
        # a caller outside the package has to name the class (import, type, new)
        home = sym["file"].rsplit("/", 1)[0]
        mentions = set(repo.grep("-w", "-F", owner, files_only=True))
        files = [f for f in files if f in mentions or f.rsplit("/", 1)[0] == home]
    elif name in COMMON:
        return []
    if len(files) > MAX_GREP_FILES:
        home = sym["file"].rsplit("/", 1)[0]
        files = sorted(files, key=lambda f: -len(_common_prefix(f, home)))[:MAX_GREP_FILES]
    if not files:
        return []

    esc = re.escape(name)
    pattern = rf"\bnew\s+{esc}\b" if constructor else rf"(?<![\w$]){esc}\s*\("
    out, seen = [], set()
    home = sym["file"].rsplit("/", 1)[0]
    files = sorted(files, key=lambda f: (-len(_common_prefix(f, home)), f))
    for path, ln, col in repo.grep_in(files, "-P", pattern):
        if len(out) >= limit:
            break
        d = _enclosing(repo, path, ln)
        if d is None or (path, d.symbol) in seen:
            continue
        if not repo.is_use(path, ln, col):
            continue
        seen.add((path, d.symbol))
        kind = "test" if TEST_PATH.search(path) else "caller"
        out.append(_as_hit(repo, d, path, f"{kind} of {'.'.join(parts[-2:])}", kind=kind))
    return out


def _common_prefix(a: str, b: str) -> str:
    n = 0
    for x, y in zip(a.split("/"), b.split("/")):
        if x != y:
            break
        n += 1
    return "/".join(a.split("/")[:n])


def _parents(header: str) -> list[str]:
    m = re.search(r"\b(?:extends|implements|with|:)\s+(.*)$", header)
    if not m:
        return []
    names = re.findall(r"\b([A-Z]\w+)", re.sub(r"<[^<>]*>", "", m.group(1)))
    return [n for n in names if n not in {"Object", "Serializable", "Closeable", "AutoCloseable", "Comparable",
                                          "Runnable", "Logging", "Disposable", "IDisposable", "Product"}][:3]


def _siblings(repo: Repo, sym: dict, limit: int) -> list[Hit]:
    """Same method in subclasses, and in other implementations of the class's parents."""
    parts = sym["symbol"].split(".")
    if sym["kind"] != "func" or len(parts) < 2:
        return []
    name, owner = parts[-1], parts[-2]
    owner_def = next((d for d in repo.defs(sym["file"]) if d.kind == "scope" and d.symbol.endswith(owner)), None)
    targets = [owner] + (_parents(owner_def.header) if owner_def else [])
    out, seen = [], set()
    for t in targets:
        pat = rf"(extends|implements|with|:)\s+([\w.<>, ]*\b)?{re.escape(t)}\b"
        for path in repo.grep("-E", pat, files_only=True)[:40]:
            for d in repo.defs(path):
                if d.kind == "func" and d.symbol.endswith("." + name) and (path, d.symbol) not in seen:
                    seen.add((path, d.symbol))
                    rel = "override" if t == owner else f"sibling ({t})"
                    out.append(_as_hit(repo, d, path, f"{rel} of {owner}.{name}", kind="sibling"))
                    if len(out) >= limit:
                        return out
    return out


def _tests(repo: Repo, sym: dict, limit: int) -> list[Hit]:
    parts = sym["symbol"].split(".")
    owner = parts[0]
    name = parts[-1]
    out = []
    for path in repo.grep("-w", "-F", owner, files_only=True):
        if not TEST_PATH.search(path):
            continue
        for d in repo.defs(path):
            if d.kind == "func" and re.search(rf"\b{re.escape(name)}\b", d.text):
                out.append(_as_hit(repo, d, path, f"test using {owner}.{name}", kind="test"))
                break
        if len(out) >= limit:
            break
    return out


def _callees(repo: Repo, sym: dict, added: str, removed: str, limit: int) -> list[Hit]:
    new = set(re.findall(r"\b([a-zA-Z_]\w{3,})\s*\(", added)) - set(re.findall(r"\b([a-zA-Z_]\w{3,})\s*\(", removed))
    new -= COMMON
    out = []
    for name in sorted(new)[:10]:
        files = repo.grep("-w", "-F", name, files_only=True)
        if not files or len(files) > 50:
            continue
        for path in files:
            d = next((d for d in repo.defs(path) if d.kind == "func" and (d.symbol.endswith("." + name) or d.symbol == name)), None)
            if d:
                out.append(_as_hit(repo, d, path, f"newly called by {sym['symbol']}", kind="callee"))
                break
        if len(out) >= limit:
            break
    return out


def _frames(repo: Repo, frames: list, limit: int) -> list[Hit]:
    out, seen = [], set()
    for where, func in frames:
        cls = where.rsplit(".", 1)[-1].split("$")[0] if "/" not in where else where.rsplit("/", 1)[-1].split(".")[0]
        if not cls or not func or (cls, func) in seen:
            continue
        seen.add((cls, func))
        for path in repo.grep("-w", "-F", cls, files_only=True):
            if path.rsplit("/", 1)[-1].split(".")[0] != cls:
                continue
            d = next((d for d in repo.defs(path) if d.kind == "func" and d.symbol.endswith(f"{cls}.{func}")), None)
            if d:
                out.append(_as_hit(repo, d, path, f"in stack trace: {cls}.{func}", kind="frame"))
                break
        if len(out) >= limit:
            break
    return out


ORDER = {"caller": 0, "test": 1, "sibling": 2, "callee": 3, "frame": 4}
RISKY = ("signature", "new_throw", "return", "nullability", "removed")


def structural(repo: Repo, delta: list[dict], files, frames: list) -> list[Hit]:
    syms = sorted(delta, key=lambda s: (not any(k in RISKY for k in s["change"]), s["kind"] != "func"))[:MAX_SYMBOLS]
    diff_by_file = {f.path: f for f in files}
    hits = []
    for s in syms:
        hits += _usages(repo, s, MAX_PER_SYMBOL)
        hits += _siblings(repo, s, 3)
        hits += _tests(repo, s, 2)
        f = diff_by_file.get(s["file"])
        if f is not None:
            added = "\n".join(l[1:] for h in f.hunks for l in h["lines"] if l.startswith("+"))
            removed = "\n".join(l[1:] for h in f.hunks for l in h["lines"] if l.startswith("-"))
            hits += _callees(repo, s, added, removed, 2)
    hits += _frames(repo, frames, 5)
    out, seen = [], set()
    for h in sorted(hits, key=lambda h: ORDER[h.extra["kind"]]):     # stable: keeps symbol priority
        if (h.path, h.start) not in seen:
            seen.add((h.path, h.start))
            out.append(h)
    return out


# ---------------------------------------------------------------- bm25
def words(text: str) -> list[str]:
    """Lower-case words with identifiers split: flushRegion -> flush, region."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    return [w for w in re.findall(r"[a-z][a-z0-9]{2,}", text.lower()) if w not in STOP]


def query_text(bug: dict, frames: list) -> str:
    desc = " ".join(bug["description"].split()[:200])
    return " ".join([bug["summary"], desc] + [f"{c} {m}" for c, m in frames])


def bm25(repo: Repo, query: str, n_files: int, top: int = 50) -> list[Hit]:
    """BM25 over every chunk at the base revision when the lexical index covers
    it, else the grep-based approximation."""
    metas, coverage = revision_chunks(repo)
    if len(repo.unindexed) < 3000 and coverage > 0 and _index_path(repo.project, "_bm25").exists():
        return bm25_index(repo, query, metas, top)
    return bm25_grep(repo, query, n_files, top)


def bm25_index(repo: Repo, query: str, metas: list, top: int = 50, k1=1.2, b=0.75) -> list[Hit]:
    q = Counter(words(query))
    if not q:
        return []
    by_hash = {}
    for m in metas:
        by_hash.setdefault(m[0], m)
    db = _open_ro(_index_path(repo.project, "_bm25"))
    n = len(by_hash)
    tf: dict[str, dict[str, int]] = {}
    for w in q:
        rows = [(h, c) for h, c in db.execute("select hash, tf from postings where word = ?", (w,)) if h in by_hash]
        if rows:
            tf[w] = dict(rows)
    # files the index does not have yet are chunked and counted here
    extra = {}
    for path in repo.unindexed:
        for c in chunk_file(path, repo.source(path) or b""):
            h = chunk_hash(path, c.text)
            if h in by_hash:
                continue
            counts = Counter(words(c.text))
            by_hash[h] = (h, path, c.start, c.end, c.symbol)
            extra[h] = sum(counts.values())
            n += 1
            for w in q:
                if w in counts:
                    tf.setdefault(w, {})[h] = counts[w]
    if not tf:
        return []
    dl = dict(extra)
    cl = [h for h in by_hash if h not in extra]
    for i in range(0, len(cl), 900):
        part = cl[i:i + 900]
        dl.update(db.execute(f"select hash, dl from chunks where hash in ({','.join('?' * len(part))})", part))
    avg = sum(dl.values()) / max(1, len(dl))       # this revision's chunks, as in exhaustive BM25
    idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in tf.items()}
    scores = Counter()
    for w, posting in tf.items():
        for h, f in posting.items():
            d = dl.get(h, avg)
            scores[h] += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * d / avg))
    hits = []
    for rank, (h, sc) in enumerate(scores.most_common(top)):
        _, path, start, end, sym = by_hash[h]
        hits.append(Hit(path, start, end, sym, f"bm25 #{rank + 1}", "bm25", repo.lines(path, start, end), score=sc))
    return hits


def bm25_grep(repo: Repo, query: str, n_files: int, top: int = 50, k1=1.2, b=0.75) -> list[Hit]:
    """Approximate BM25 for revisions without an index. Document frequencies are
    counted per file with git grep; only files containing a query word that is
    in < 20% of files are chunked and scored."""
    q = Counter(words(query))
    if not q:
        return []
    df = {w: len(repo.grep("-i", "-F", w, files_only=True)) for w in list(q)[:40]}
    idf = {w: math.log(1 + (n_files - d + 0.5) / (d + 0.5)) for w, d in df.items() if d}
    rare = sorted((w for w, d in df.items() if 0 < d < 0.2 * n_files), key=lambda w: -idf[w])[:12]
    if not rare:
        return []
    files = repo.grep("-i", "-F", *[x for w in rare for x in ("-e", w)], files_only=True)
    score_f = Counter()
    for w in rare[:6]:                                   # rank candidate files by their rarest words
        for f in repo.grep("-i", "-F", w, files_only=True):
            score_f[f] += idf[w]
    files = sorted(files, key=lambda f: -score_f[f])[:400]

    chunks = []
    for path in files:
        src = repo.source(path)
        for c in chunk_file(path, src or b""):
            chunks.append((path, c))
    if not chunks:
        return []
    tfs = [Counter(words(c.text)) for _, c in chunks]
    avg = sum(sum(t.values()) for t in tfs) / len(tfs)
    scored = []
    for (path, c), tf in zip(chunks, tfs):
        dl = sum(tf.values())
        s = sum(idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / avg)) for w in q if w in tf)
        if s > 0:
            scored.append((s, path, c))
    scored.sort(key=lambda x: -x[0])
    return [Hit(path, c.start, c.end, c.symbol, f"bm25 #{i + 1}", "bm25", c.text, score=s)
            for i, (s, path, c) in enumerate(scored[:top])]


# ---------------------------------------------------------------- dense
@lru_cache(maxsize=1)
def _embedder():
    from .embed import Embedder
    return Embedder()


def _index_path(project: str, suffix: str = ""):
    from .embed import INDEX_DIR
    return INDEX_DIR / f"{project}{suffix}.sqlite"


def _open_ro(path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def index_db(project: str) -> sqlite3.Connection:
    return _open_ro(_index_path(project))


def revision_chunks(repo: Repo) -> tuple[list, float]:
    """(hash, path, start, end, symbol) of every indexed chunk at the base
    revision, and the share of source files the index has."""
    if repo.chunks is not None:
        return repo.chunks
    if not _index_path(repo.project).exists():
        repo.chunks = [], 0.0
        return repo.chunks
    db = index_db(repo.project)
    tree = [l.split("\t", 1) for l in _lines(repo.git("ls-tree", "-r", repo.rev))]
    pairs = [(meta.split()[2], path) for meta, path in tree if language(path) and path not in repo.changed]
    metas, have = [], set()
    for i in range(0, len(pairs), 400):
        part = pairs[i:i + 400]
        q = " or ".join(["(blob = ? and path = ?)"] * len(part))
        for path, chunks in db.execute(f"select path, chunks from files where {q}", [x for p in part for x in p]):
            have.add(path)
            for start, end, sym, h in json.loads(chunks):
                metas.append((h, path, start, end, sym))
    repo.unindexed = [p for _, p in pairs if p not in have]
    repo.chunks = metas, len(have) / max(1, len(pairs))
    return repo.chunks


def dense(repo: Repo, query: str, top: int = 50) -> tuple[list[Hit], float]:
    """Cosine similarity between the bug text and every indexed chunk at the
    base revision. Returns the hits and the share of chunks that had a vector."""
    metas, file_cov = revision_chunks(repo)
    if not metas:
        return [], 0.0
    db = index_db(repo.project)
    vecs, keep = [], []
    hashes = [m[0] for m in metas]
    found = {}
    for i in range(0, len(hashes), 900):
        part = hashes[i:i + 900]
        for h, v in db.execute(f"select hash, v from vecs where hash in ({','.join('?' * len(part))})", part):
            found[h] = v
    for m in metas:
        if m[0] in found:
            keep.append(m)
            vecs.append(np.frombuffer(found[m[0]], dtype=np.float16))
    coverage = file_cov * len(keep) / len(metas)
    if not keep:
        return [], coverage
    qv = _embedder()([query])[0].astype(np.float32)
    sims = np.stack(vecs).astype(np.float32) @ qv
    order = np.argsort(-sims)[:top]
    hits = []
    for rank, i in enumerate(order):
        h, path, start, end, sym = keep[i]
        hits.append(Hit(path, start, end, sym, f"dense #{rank + 1}", "dense", repo.lines(path, start, end),
                        score=float(sims[i])))
    return hits, coverage


# ---------------------------------------------------------------- fusion
def _overlaps(h: Hit, taken: list[Hit]) -> bool:
    return any(t.path == h.path and t.start <= h.end and h.start <= t.end for t in taken)


_COMMENT_BLOCK = re.compile(r"/\*.*?\*/|(?:^[ \t]*(?:#|//)[^\n]*\n?)+", re.S | re.M)
_PREAMBLE = re.compile(r"\s*(import |package |from \S+ import |using |'use strict'|\"use strict\"|#!)")


def boilerplate(text: str) -> bool:
    """A chunk that is only a license header and imports: nothing for the LLM."""
    s = _COMMENT_BLOCK.sub(lambda m: "" if re.search(r"licen[sc]e|copyright", m.group(0), re.I) else m.group(0), text)
    return sum(1 for l in s.splitlines() if l.strip() and not _PREAMBLE.match(l)) < 2


def fuse(struct: list[Hit], lex: list[Hit], sem: list[Hit], budget: int, struct_quota: int) -> list[Hit]:
    taken, used = [], 0
    for h in struct:
        h.tokens = tokens.count(f"{h.path} ({h.why})\n" + tokens.numbered(h.text, h.start))
        if used + h.tokens > struct_quota or _overlaps(h, taken) or boilerplate(h.text):
            continue
        taken.append(h)
        used += h.tokens

    rrf: dict[tuple, float] = {}
    best: dict[tuple, Hit] = {}
    for ranked, w in ((lex, 1.0), (sem, DENSE_WEIGHT)):
        for rank, h in enumerate(ranked):
            key = (h.path, h.start)
            rrf[key] = rrf.get(key, 0) + w / (RRF_K + rank + 1)
            if key not in best:
                best[key] = h
            else:
                best[key].why += f", {h.why}"
    for key in sorted(rrf, key=lambda k: -rrf[k]):
        h = best[key]
        h.score = rrf[key]
        h.tokens = tokens.count(f"{h.path} ({h.why})\n" + tokens.numbered(h.text, h.start))
        if used + h.tokens > budget or _overlaps(h, taken) or boilerplate(h.text):
            continue
        taken.append(h)
        used += h.tokens
    return sorted(taken, key=lambda h: (h.path, h.start))


# ---------------------------------------------------------------- without an index
def source_chunks(repo: Repo, paths=None) -> list[tuple]:
    """(path, chunk) for source files at the base revision, chunked on the spot."""
    if paths is None:
        paths = [p for p in _lines(repo.git("ls-tree", "-r", "--name-only", repo.rev))
                 if language(p) and p not in repo.changed]
    out = []
    for path in paths:
        src = repo.source(path)
        out += [(path, c) for c in chunk_file(path, src or b"")]
        repo._src.pop(path, None)
    return out


def bm25_full(repo: Repo, query: str, top: int = 50, k1=1.2, b=0.75) -> list[Hit]:
    """Exhaustive BM25 with no index: every chunk is counted on the spot (minutes per bug)."""
    q = Counter(words(query))
    chunks = [(path, c, Counter(words(c.text))) for path, c in source_chunks(repo)]
    n = len(chunks)
    df = Counter(w for _, _, tf in chunks for w in q if w in tf)
    idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
    avg = sum(sum(tf.values()) for _, _, tf in chunks) / max(1, n)
    scored = []
    for path, c, tf in chunks:
        dl = sum(tf.values())
        sc = sum(idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / avg)) for w in q if w in tf)
        if sc > 0:
            scored.append((sc, path, c))
    scored.sort(key=lambda x: -x[0])
    return [Hit(path, c.start, c.end, c.symbol, f"bm25 #{i + 1}", "bm25", c.text, score=sc)
            for i, (sc, path, c) in enumerate(scored[:top])]


def dense_pool(repo: Repo, query: str, pool_files: list[str], top: int = 50) -> list[Hit]:
    """Dense search over a small pool of files, embedded on the spot. An
    approximation of dense(): code outside the pool is never seen. The pool is
    smaller on a CPU, where embedding is 30-60x slower."""
    embed = _embedder()
    max_files = 300 if embed.device == "cuda" else 40
    seen, files = set(), []
    for f in pool_files:
        if f not in seen and f not in repo.changed and language(f):
            seen.add(f)
            files.append(f)
    chunks = source_chunks(repo, files[:max_files])
    if not chunks:
        return []
    vecs = embed([f"{path}\n{c.text}" for path, c in chunks]).astype(np.float32)
    sims = vecs @ embed([query])[0].astype(np.float32)
    order = np.argsort(-sims)[:top]
    return [Hit(chunks[i][0], chunks[i][1].start, chunks[i][1].end, chunks[i][1].symbol, f"dense #{r + 1}",
                "dense", chunks[i][1].text, score=float(sims[i])) for r, i in enumerate(order)]


def neighbors(repo: Repo, limit: int = 100) -> list[str]:
    """Source files in the same folders as the changed files."""
    dirs = {p.rsplit("/", 1)[0] for p in repo.changed if "/" in p}
    out = []
    for d in sorted(dirs):
        out += _lines(repo.git("ls-tree", "--name-only", repo.rev + ":" + d))
        out = [p if "/" in p else f"{d}/{p}" for p in out]
    return out[:limit]
