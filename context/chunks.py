"""Split source files into function-level chunks with tree-sitter.

Every function or method becomes one chunk. Code between functions (class
headers, fields, imports, top-level statements) is grouped into chunks of
consecutive lines. Nothing is longer than MAX_CHARS (~400 tokens).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache

import tree_sitter as ts
import tree_sitter_language_pack as tslp

MAX_CHARS = 1600
MAX_FILE_BYTES = 400_000

LANGS = {
    ".java": "java", ".scala": "scala", ".py": "python",
    ".ts": "typescript", ".tsx": "tsx", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".cxx": "cpp",
    ".rs": "rust", ".rb": "ruby", ".go": "go",
}

FUNCS = {
    "method_declaration", "constructor_declaration", "compact_constructor_declaration",
    "function_definition", "function_declaration", "generator_function_declaration",
    "method_definition", "function_item", "method", "singleton_method",
}

SCOPES = ("class", "interface", "object", "trait", "module", "impl", "namespace", "enum", "struct", "record")

SKIP_DIRS = ("node_modules/", "/vendor/", "third_party/", "thirdparty/", "/generated/",
             "gen-java/", "gen-py/", "gtest/", "googletest/", "third-party/", "/target/", "/build/", "/dist/", "/out/")


@dataclass
class Chunk:
    start: int          # 1-based, inclusive
    end: int
    symbol: str         # enclosing class/function names, dot-separated; "" for gap chunks
    text: str


def language(path: str) -> str | None:
    dot = path.rfind(".")
    if dot < 0 or path.endswith(".min.js"):
        return None
    if any(d in "/" + path for d in SKIP_DIRS):
        return None
    return LANGS.get(path[dot:].lower())


@lru_cache(maxsize=None)
def parser(lang: str) -> ts.Parser:
    return ts.Parser(tslp.get_language(lang))


def chunk_hash(path: str, text: str) -> str:
    return hashlib.sha1(f"{path}\n{text}".encode()).hexdigest()


def _name(node: ts.Node) -> str | None:
    n = node.child_by_field_name("name")
    if n is None and node.type == "function_definition":     # C/C++: name sits in the declarator
        d = node.child_by_field_name("declarator")
        while d is not None and d.child_by_field_name("declarator") is not None:
            d = d.child_by_field_name("declarator")
        n = d
    return n.text.decode(errors="replace") if n is not None else None


def _functions(node: ts.Node, scope: list[str], out: list):
    # A stack, not recursion, for the nodes in between: a long "a" + "b" + ... nests thousands deep.
    stack = node.children[::-1]
    while stack:
        child = stack.pop()
        name = _name(child)
        if child.type in FUNCS:
            sym = ".".join(scope + [name or "?"])
            size = child.end_byte - child.start_byte
            inner = []
            if size > MAX_CHARS:
                _functions(child, scope + [name or "?"], inner)
            if inner:
                out.extend(inner)
            else:
                out.append((child.start_point[0], child.end_point[0], sym))
        elif name and any(k in child.type for k in SCOPES):
            _functions(child, scope + [name], out)
        else:
            stack.extend(child.children[::-1])


@dataclass
class Definition:
    start: int          # 1-based, inclusive
    end: int
    symbol: str
    kind: str           # "func" or "scope" (class, interface, module, ...)
    header: str         # text before the body: signature, or class line
    text: str


def definitions(path: str, source: bytes) -> list[Definition]:
    """Every function and class-like node in the file, nested ones included."""
    lang = language(path)
    if lang is None:
        return []
    out = []

    def walk(node, scope):
        stack = node.children[::-1]
        while stack:
            child = stack.pop()
            name = _name(child)
            kind = "func" if child.type in FUNCS else \
                "scope" if name and any(k in child.type for k in SCOPES) else None
            if kind:
                sym = ".".join(scope + [name or "?"])
                body = child.child_by_field_name("body")
                cut = body.start_byte if body is not None else child.end_byte
                header = source[child.start_byte:cut].decode(errors="replace")
                text = child.text.decode(errors="replace")
                out.append(Definition(child.start_point[0] + 1, child.end_point[0] + 1, sym, kind,
                                      " ".join(header.split()), text))
                walk(child, scope + [name or "?"])
            else:
                stack.extend(child.children[::-1])

    walk(parser(lang).parse(source).root_node, [])
    return out


def _split(lines: list[str], lo: int, hi: int, symbol: str, out: list[Chunk]):
    """Lines lo..hi (0-based, inclusive) into pieces of at most MAX_CHARS."""
    start, size = lo, 0
    for i in range(lo, hi + 1):
        n = len(lines[i]) + 1
        if size and size + n > MAX_CHARS:
            out.append(Chunk(start + 1, i, symbol, "\n".join(lines[start:i])))
            start, size = i, 0
        size += n
    text = "\n".join(lines[start:hi + 1])
    if len("".join(text.split())) >= 30 or (symbol and text.strip()):    # drop lone braces
        out.append(Chunk(start + 1, hi + 1, symbol, text))


def chunk_file(path: str, source: bytes) -> list[Chunk]:
    lang = language(path)
    if lang is None or len(source) > MAX_FILE_BYTES:
        return []
    lines = source.decode(errors="replace").split("\n")
    tree = parser(lang).parse(source)
    funcs = []
    _functions(tree.root_node, [], funcs)
    funcs.sort()

    out: list[Chunk] = []
    pos = 0
    for lo, hi, sym in funcs:
        if lo < pos:            # nested in a function we already took
            continue
        if lo > pos:
            _split(lines, pos, lo - 1, "", out)
        _split(lines, lo, hi, sym, out)
        pos = hi + 1
    if pos < len(lines):
        _split(lines, pos, len(lines) - 1, "", out)
    return out
