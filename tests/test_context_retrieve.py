"""Stage 2: the three retrieval channels, on a small Java repository."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tree_sitter_language_pack")
pytest.importorskip("transformers")

from conftest import CLIENT, JAVA
from context import retrieve
from context.chunks import chunk_file
from context.patch import delta, parse_diff
from context.retrieve import Hit, Repo, _parents, boilerplate, bm25_full, bm25_grep, fuse, neighbors, structural, words

CHANGED = {JAVA + "Store.java"}


@pytest.fixture
def repo(java_project):
    return Repo("hadoop", java_project.base, CHANGED)


@pytest.fixture
def hits(java_project, repo):
    files = parse_diff(java_project.diff)
    d = delta("hadoop", {"base_sha": java_project.base, "head_sha": java_project.head}, files)
    return structural(repo, d, files, [("org.apache.hadoop.app.Client", "unrelated")])


def test_structural_finds_callers_tests_overrides_and_frames(hits):
    found = {(h.path.rsplit("/", 1)[-1], h.symbol): h.extra["kind"] for h in hits}
    # Client.java holds form feeds and Größe.java has a non-ASCII path: both broke the Windows run.
    assert found[("Client.java", "Client.sendHeartbeat")] == "caller"
    assert found[("Größe.java", "Groesse.measure")] == "caller"
    assert found[("StoreTest.java", "StoreTest.testPut")] == "test"
    assert found[("DiskStore.java", "DiskStore.put")] == "sibling"
    assert found[("Client.java", "Client.unrelated")] == "frame"    # from the trace, not from the comment


def test_structural_never_returns_a_changed_file_and_starts_with_callers(hits):
    assert all(h.path not in CHANGED for h in hits)
    kinds = [retrieve.ORDER[h.extra["kind"]] for h in hits]
    assert kinds == sorted(kinds)
    assert len({(h.path, h.start) for h in hits}) == len(hits)


def test_private_methods_have_no_outside_callers(repo):
    sym = {"symbol": "Store.put", "file": JAVA + "Store.java", "header": "private void put(String key)"}
    assert retrieve._usages(repo, sym, 5) == []
    sym["header"] = "void put(String key)"
    assert len(retrieve._usages(repo, sym, 1)) == 1


def test_names_with_regex_characters_are_literal(repo):
    for name in ("put$x", "a(b", "x.*"):
        assert retrieve._usages(repo, {"symbol": name, "file": "x.ts", "header": ""}, 5) == []


def test_lines_and_source(repo):
    assert repo.lines(JAVA + "Client.java", 3, 4) == "public class Client {\n    private Store store;"
    assert repo.source("missing.java") is None
    assert repo.defs("missing.java") == []
    assert repo.is_use(JAVA + "Client.java", 7, 15)
    assert not repo.is_use(JAVA + "Client.java", 11, 18)        # inside the comment
    assert not repo.is_use(JAVA + "DiskStore.java", 5, 17)      # a declaration
    assert not repo.is_use("missing.java", 1, 1)


def test_words_split_identifiers():
    assert words("flushRegion HTTPServer max_size2 the") == ["flush", "region", "http", "server", "max", "size2"]


def test_bm25_ranks_the_matching_method_first(repo):
    full = bm25_full(repo, "sending a heartbeat fails for this name")
    assert full[0].symbol == "Client.sendHeartbeat"
    assert all(h.path not in CHANGED for h in full)
    assert bm25_grep(repo, "heartbeat", n_files=100)[0].symbol == "Client.sendHeartbeat"
    assert bm25_full(repo, "zzz") == [] and bm25_grep(repo, "the", 5) == []


def test_parents_and_neighbors(repo):
    assert _parents("class A extends Base<Item> implements Doer, Closeable") == ["Base", "Doer"]
    assert _parents("class A") == []
    assert JAVA + "Client.java" in neighbors(repo)


def test_boilerplate():
    assert boilerplate("/* Licensed to the ASF */\npackage a;\nimport b;\nimport c;")
    assert not boilerplate("/** Adds two numbers. */\nint add() {\n return 1;\n}")


def _hit(path, start, text="alpha beta\ngamma delta", end=None, channel="bm25", why="w"):
    return Hit(path, start, end or start + 1, "", why, channel, text)


def test_fuse_weights_budget_quota_and_overlap(fake_tokenizer):
    lex = [_hit("l.java", 1), _hit("both.java", 1, why="bm25 #2")]
    sem = [_hit("d.java", 1), _hit("both.java", 1, why="dense #2")]
    got = {h.path: h for h in fuse([], lex, sem, 10_000, 0)}
    assert got["both.java"].score > got["d.java"].score > got["l.java"].score      # found twice; dense counts double
    assert got["both.java"].why == "bm25 #2, dense #2"

    size = got["l.java"].tokens
    struct = [_hit("s1.java", 1, channel="structural"), _hit("s2.java", 1, channel="structural")]
    got = fuse(struct, [_hit("s1.java", 2), _hit("l.java", 1)], [], 2 * size + 5, size + 5)
    assert [h.path for h in got] == ["l.java", "s1.java"]       # quota holds one; overlapping s1 is not repeated
    assert sum(h.tokens for h in got) <= 2 * size + 5
    assert fuse(struct, lex, sem, 0, 0) == []


class HashEmbedder:
    """Bag-of-words vectors: deterministic, and close texts stay close."""
    device = "cpu"

    def __call__(self, texts):
        out = np.zeros((len(texts), 768), np.float32)
        for i, t in enumerate(texts):
            for w in words(t):
                out[i, sum(ord(c) * 31 ** k for k, c in enumerate(w)) % 768] += 1
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)).astype(np.float16)


class SerialPool:
    def imap_unordered(self, fn, jobs, chunksize=1):
        return map(fn, jobs)


@pytest.fixture
def index(java_project, tmp_path, monkeypatch):
    """Dense and BM25 indexes of the base revision, built without the real model."""
    pytest.importorskip("torch")
    from context import embed, lexical

    folder = tmp_path / "in dex #1"             # a space and a '#' must not break the SQLite URI
    monkeypatch.setattr(embed, "INDEX_DIR", folder)
    monkeypatch.setattr(lexical, "INDEX_DIR", folder)
    monkeypatch.setattr(retrieve, "_embedder", lambda: HashEmbedder())
    embed.index_project("hadoop", HashEmbedder(), SerialPool(), [java_project.base])
    lexical.index_project("hadoop", SerialPool())
    return SimpleNamespace(embed=embed, lexical=lexical, folder=folder)


def test_index_gives_the_same_bm25_as_counting_on_the_spot(index, repo):
    query = "sending a heartbeat fails for this name in store"
    fast, full = retrieve.bm25(repo, query, 6), bm25_full(repo, query)
    assert {(h.path, h.start): round(h.score, 6) for h in fast} == {(h.path, h.start): round(h.score, 6) for h in full}


def test_dense_search_uses_the_index(index, repo):
    hits, coverage = retrieve.dense(repo, "send heartbeat client name")
    assert coverage == 1.0
    assert hits[0].symbol == "Client.sendHeartbeat"
    assert hits[0].text == "\n".join(CLIENT.split("\n")[hits[0].start - 1:hits[0].end])
    assert all(h.path not in CHANGED for h in hits)


def test_index_is_resumable_and_later_files_are_not_returned(index, java_project, repo):
    later = java_project.repo.commit("later", {JAVA + "Later.java": "class Later { void heartbeat() { int name = 1; } }\n"},
                                     "2021-05-01T10:00:00+00:00")
    index.embed.index_project("hadoop", HashEmbedder(), SerialPool(), [java_project.base, later])
    index.lexical.index_project("hadoop", SerialPool())
    index.lexical.index_project("hadoop", SerialPool())
    assert not any("Later" in h.path for h in retrieve.dense(repo, "heartbeat name")[0])
    assert not any("Later" in h.path for h in retrieve.bm25(repo, "heartbeat name", 6))
    newer = Repo("hadoop", later, set())
    assert any("Later" in h.path for h in retrieve.dense(newer, "heartbeat name")[0])
    db = index.lexical.open_db("hadoop")
    assert db.execute("select count(*) from postings").fetchone() == \
        db.execute("select count(*) from (select distinct word, hash from postings)").fetchone()


def test_bm25_counts_files_the_index_does_not_have(index, java_project):
    later = java_project.repo.commit("later", {JAVA + "Later.java": "class Later { void zebra() { int name = 1; } }\n"},
                                     "2021-05-01T10:00:00+00:00")
    assert retrieve.bm25(Repo("hadoop", later, set()), "zebra", 7)[0].symbol == "Later.zebra"


def test_without_an_index(repo, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from context import embed

    monkeypatch.setattr(embed, "INDEX_DIR", tmp_path / "none")
    monkeypatch.setattr(retrieve, "_embedder", lambda: HashEmbedder())
    assert retrieve.dense(repo, "x") == ([], 0.0)
    assert retrieve.bm25(repo, "heartbeat", 100)[0].symbol == "Client.sendHeartbeat"
    pool = retrieve.dense_pool(repo, "send heartbeat client", [JAVA + "Client.java", JAVA + "Store.java", "README.md"])
    assert pool[0].symbol == "Client.sendHeartbeat" and {h.path for h in pool} == {JAVA + "Client.java"}


def test_chunks_of_the_index_match_the_source(index, repo):
    metas, _ = retrieve.revision_chunks(repo)
    for _, path, start, end, symbol in metas:
        assert any((c.start, c.end, c.symbol) == (start, end, symbol) for c in chunk_file(path, repo.source(path)))
