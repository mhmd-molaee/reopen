"""Tests for the second retrieval pass (context/followup.py)."""
from context import followup
from context.followup import names, near, needs_followup, wanted
from context.patch import parse_diff


def test_names_takes_owner_member_and_drops_the_bare_owner():
    syms, paths = names("The material does not show how ITerminalGroupService.activeInstance resolves "
                        "for these context-menu invocations")
    assert syms == ["ITerminalGroupService.activeInstance"]
    assert paths == []


def test_names_finds_paths_code_spans_and_camel_case():
    syms, paths = names("The hbase-shaded-mapreduce/pom.xml diff is omitted; how `viewport._innerRefresh` "
                        "behaves and whether RpcExecutor.resizeQueues handles it; the StoreEngine implementation")
    assert paths == ["hbase-shaded-mapreduce/pom.xml"]
    assert syms == ["viewport._innerRefresh", "RpcExecutor.resizeQueues", "StoreEngine"]


def test_names_ignores_prose_short_names_and_common_types():
    assert names("The backing command's implementation is not included.") == ([], [])
    assert names("It may throw IllegalStateException or return a String.") == ([], [])


def test_needs_followup_and_wanted():
    unclear = {"evidence_status": "sufficient", "missing_evidence": "",
               "conditions": [{"addressed": "unclear", "unhandled_part": "how fooBar is called"},
                              {"addressed": "yes", "unhandled_part": "ignored"}]}
    assert needs_followup(unclear)
    assert wanted(unclear) == "how fooBar is called"
    assert needs_followup({"evidence_status": "insufficient", "conditions": []})
    assert not needs_followup({"evidence_status": "sufficient", "conditions": [{"addressed": "yes"}]})


def test_near():
    assert near("a/b", "a/b") and near("a/b", "a/b/c") and near("a/b/c", "a/b")
    assert not near("a/b", "a/b/c/d") and not near("a/bc", "a/b/x") and not near("a/x", "a/y")


DIFF = """diff --git a/src/A.java b/src/A.java
--- a/src/A.java
+++ b/src/A.java
@@ -3,3 +3,4 @@ class A {
   void f() {
-    g();
+    g();
+    h();
   }
diff --git a/pom.xml b/pom.xml
--- a/pom.xml
+++ b/pom.xml
@@ -1,1 +1,1 @@
-<v>1</v>
+<v>2</v>
"""


class FakeRepo:
    def __init__(self, defs):
        self._defs = defs

    def defs(self, path):
        return self._defs.get(path, [])


class D:
    def __init__(self, start, end, symbol, kind="func"):
        self.start, self.end, self.symbol, self.kind = start, end, symbol, kind


def test_enclosing_picks_the_innermost_changed_function_once():
    repo = FakeRepo({"src/A.java": [D(1, 9, "A", "scope"), D(3, 6, "A.f"), D(8, 9, "A.k")]})
    got = followup.enclosing(repo, parse_diff(DIFF))
    assert [(p, d.symbol) for p, d in got] == [("src/A.java", "A.f")]      # pom.xml: not code


def test_omitted_diffs_puts_back_only_named_omitted_files():
    ctx = {"patch": {"summarized": ["pom.xml: diff omitted for space, +1 -1 lines",
                                    "src/A.java: diff omitted for space, +2 -1 lines"]}}
    record = {"inputs": {"patch": {"diff": DIFF}}}
    text, used, gone = followup.omitted_diffs(record, ctx, ["pom.xml"], "the pom.xml diff is omitted")
    assert used == ["pom.xml"] and gone == ["pom.xml: diff omitted for space, +1 -1 lines"]
    assert "+<v>2</v>" in text and "h();" not in text
    assert followup.omitted_diffs(record, {"patch": {"summarized": []}}, [], "x") == ("", [], [])
