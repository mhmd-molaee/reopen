"""Stage 1b/1c: diff parsing, file kinds and the changed-symbol set."""
import pytest

pytest.importorskip("tree_sitter_language_pack")

from conftest import JAVA, STORE
from context.patch import FileDiff, _changed_lines, delta, file_kind, parse_diff, process_patch

DIFF = """diff --git a/old/A.java b/new/A.java
similarity index 90%
rename from old/A.java
rename to new/A.java
--- a/old/A.java
+++ b/new/A.java
@@ -10,4 +10,5 @@ class A {
 keep
--- sql comment removed
+++ counter;
+added
 keep
\\ No newline at end of file
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-x = 1
diff --git a/logo.png b/logo.png
Binary files a/logo.png and b/logo.png differ
"""


def test_parse_diff_paths_counts_and_line_numbers():
    a, gone, logo = parse_diff(DIFF)
    assert (a.old_path, a.new_path, a.added, a.removed) == ("old/A.java", "new/A.java", 2, 1)
    assert _changed_lines(a) == ({11}, {11, 12})    # "--- sql" and "+++ counter" are content, not headers
    assert gone.new_path is None and gone.path == "gone.py"
    assert logo.binary and file_kind(logo) == "binary"
    assert parse_diff("") == []


def test_text_round_trip():
    assert parse_diff(parse_diff(DIFF)[0].text())[0].hunks == parse_diff(DIFF)[0].hunks


@pytest.mark.parametrize("path, kind", [
    ("yarn.lock", "lock"), ("a/node_modules/x/i.js", "vendored"), ("web/jquery.min.js", "vendored"),
    ("gen-java/Foo.java", "generated"), ("docs/a.md", "docs"), ("src/A.java", "source"),
    ("hbase-server/pom.xml", "config"), ("conf/cassandra.yaml", "config"), ("requirements-dev.txt", "config"),
    ("src/site/xdoc/index.xml", "docs"), ("doc/pom.xml", "docs"), ("dev/create-release/do-release.sh", "source")])
def test_file_kind(path, kind):
    assert file_kind(FileDiff(path, path)) == kind


def test_tool_made_files_are_summarised():
    diff = ("diff --git a/yarn.lock b/yarn.lock\n--- a/yarn.lock\n+++ b/yarn.lock\n@@ -1,2 +1,2 @@\n"
            ' lodash@^4:\n-  version "4.1.0"\n+  version "4.2.0"\n'
            "diff --git a/src/A.java b/src/A.java\n--- a/src/A.java\n+++ b/src/A.java\n@@ -1 +1 @@\n-a\n+b\n")
    out = process_patch({"diff": diff})
    assert [f.path for f in out["shown"]] == ["src/A.java"]
    assert out["summarized"] == ["yarn.lock: lock file, versions changed: lodash 4.1.0 -> 4.2.0"]


def test_delta_finds_the_method_and_the_new_throw(java_project):
    patch = {"base_sha": java_project.base, "head_sha": java_project.head}
    (d,) = delta("hadoop", patch, parse_diff(java_project.diff))
    assert d["symbol"] == "Store.put" and d["kind"] == "func"
    assert d["change"] == ["new_throw", "nullability"]


def _delta_after(java_project, text):
    head = java_project.repo.commit("change", {JAVA + "Store.java": text}, "2021-04-01T10:00:00+00:00")
    return delta("hadoop", {"base_sha": java_project.base, "head_sha": head},
                 parse_diff(java_project.repo.diff(java_project.base, head)))


def test_overloads_are_matched_by_signature(java_project):
    # Only the body of get(String) changes. get(String, int) has the same name and must not make it a signature change.
    (d,) = _delta_after(java_project, STORE.replace("return size;", "int n = size;\n        return size;"))
    assert (d["symbol"], d["change"]) == ("Store.get", ["body"])


def test_a_new_overload_is_an_addition(java_project):
    extra = "    public int get(String key, int fallback) {"
    (d,) = _delta_after(java_project, STORE.replace(
        extra, "    public int get(long id) {\n        return 7;\n    }\n\n" + extra))
    assert (d["symbol"], d["change"]) == ("Store.get", ["added"])


def test_a_changed_parameter_is_a_signature_change(java_project):
    (d,) = _delta_after(java_project, STORE.replace("void put(String key)", "void put(String key, int n)"))
    assert (d["symbol"], d["change"]) == ("Store.put", ["signature"])


def test_a_removed_method(java_project):
    gone = "    public void put(String key) {\n        size = size + 1;\n    }\n\n"
    assert gone in STORE
    (d,) = _delta_after(java_project, STORE.replace(gone, ""))
    assert (d["symbol"], d["change"]) == ("Store.put", ["removed"])


def test_delta_without_a_base_commit_does_not_fail():
    assert delta("hadoop", {"base_sha": None, "head_sha": None}, []) == []
