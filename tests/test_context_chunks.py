"""Function-level chunks and definitions."""
import pytest

pytest.importorskip("tree_sitter_language_pack")

from conftest import STORE
from context.chunks import MAX_CHARS, chunk_file, chunk_hash, definitions, language


def test_chunks_cover_the_file_without_overlap():
    chunks = chunk_file("Store.java", STORE.encode())
    assert [c.symbol for c in chunks if c.symbol] == ["Store.put", "Store.get", "Store.get"]
    lines = STORE.split("\n")
    last = 0
    for c in chunks:
        assert c.start > last
        last = c.end
        assert c.text == "\n".join(lines[c.start - 1:c.end])


def test_definitions_have_header_and_scope():
    defs = {(d.symbol, d.header): d for d in definitions("Store.java", STORE.encode())}
    assert ("Store.get", "public int get(String key, int fallback)") in defs
    assert defs[("Store", "public class Store")].kind == "scope"


@pytest.mark.parametrize("path, source, symbols", [
    ("a.py", "class A:\n    def f(self):\n        def g():\n            pass\n        return g\n", {"A", "A.f", "A.f.g"}),
    ("a.ts", "export class A {\n  run(): void {}\n}\nfunction b() {}\n", {"A", "A.run", "b"}),
    ("A.scala", "object A {\n  def f(x: Int): Int = x + 1\n}\n", {"A", "A.f"}),
])
def test_languages(path, source, symbols):
    assert symbols <= {d.symbol for d in definitions(path, source.encode())}


def test_long_functions_are_split():
    body = "\n".join(f"        int value{i} = {i};" for i in range(200))
    chunks = chunk_file("A.java", f"class A {{\n    void f() {{\n{body}\n    }}\n}}\n".encode())
    parts = [c for c in chunks if c.symbol == "A.f"]
    assert len(parts) > 1 and all(len(c.text) <= MAX_CHARS for c in parts)


def test_deeply_nested_expressions_do_not_hit_the_recursion_limit():
    source = ("class A { String f() { return " + "+".join(['"a"'] * 4000) + "; } }").encode()
    assert [d.symbol for d in definitions("A.java", source)] == ["A", "A.f"]
    assert chunk_file("A.java", source)


def test_skipped_files():
    assert language("a/node_modules/b.js") is None
    assert language("x.min.js") is None and language("README") is None and language("a.txt") is None
    assert chunk_file("a.txt", b"hello") == []


def test_hash_depends_on_the_path():
    assert chunk_hash("a", "t") != chunk_hash("b", "t")
