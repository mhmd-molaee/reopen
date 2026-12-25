"""Bot comments, file kinds, and which GitBugs issues are selected."""
import pytest

from reopen_data import config, gitbugs
from reopen_data.bots import human_comments, is_bot
from reopen_data.filekinds import file_kind, is_test


@pytest.mark.parametrize("author, body, expected", [
    ("ASF GitHub Bot", "", True), ("github-actions[bot]", None, True), ("vscodenpa", "x", True),
    ("Jane Abbot", "x", False), (None, None, False), ("robot", "hello", False),
    ("Someone", "User 'x' has created a pull request for this issue:\nhttps://...", True),
    ("Someone", "I think User 'x' has created a pull request for this issue:", False)])
def test_is_bot(author, body, expected):
    assert is_bot(author, body) is expected


def test_human_comments():
    comments = [{"author": "Hudson", "body": "ok"}, {"author": "Ann", "body": "hi"}]
    assert human_comments(comments) == comments[1:]


@pytest.mark.parametrize("path, kind", [
    ("src/main/java/A.java", "source"), ("src/test/java/A.java", "test"), ("core/ASuite.scala", "test"),
    ("a/vendor/x.js", "vendored"), ("yarn.lock", "lock"), ("docs/x.png", "docs"), ("README.md", "docs"),
    ("pom.xml", "config/build"), ("conf/a.yaml", "config/build"), ("src/main/resources/a.xml", "source"),
    ("x/gen-java/T.java", "generated"), ("a_pb2.py", "generated")])
def test_file_kind(path, kind):
    assert file_kind(path) == kind
    assert is_test(path) is (kind == "test")


def test_file_kind_uses_the_first_lines_and_the_binary_flag():
    assert file_kind("a/B.java", head="// DO NOT EDIT\nclass B {}") == "generated"
    assert file_kind("a/B.java", head="\n" * 30 + "// DO NOT EDIT") == "source"
    assert file_kind("a/B.java", binary=True) == "binary"


def test_select_ids(data_dirs):
    project = config.PROJECTS["hbase"]
    project.csv_path.parent.mkdir(parents=True)
    project.csv_path.write_text("Issue id,Status,Resolution\n 1 ,Resolved,Fixed\n2,Closed,Duplicate\n"
                                "3,Reopened,\n4,Resolved,Fixed\n", encoding="utf-8")
    assert gitbugs.select_ids(project) == ["1", "3", "4"]
    assert gitbugs.select_ids(project, resolutions=None) == ["1", "2", "3", "4"]
    assert gitbugs.select_ids(project, ids=[7]) == ["7"]
    sample = gitbugs.select_ids(project, sample=2, seed=1)
    assert len(sample) == 2 and sample == gitbugs.select_ids(project, sample=2, seed=1)
