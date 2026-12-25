import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TESTS = Path(__file__).resolve().parent
for entry in (ROOT, SRC, TESTS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    """Point every data directory at a temporary folder, so no test reads or writes real data."""
    from reopen_data import config

    for name, sub in (("DATA_DIR", "data"), ("RAW_DIR", "data/raw"), ("SUBMISSION_DIR", "data/raw_submission"),
                      ("PROCESSED_DIR", "data/processed"), ("ROSTER_DIR", "data/raw_roster"),
                      ("FEATURES_DIR", "data/features"), ("REPOS_DIR", "repos"), ("GITBUGS_DIR", "gitbugs")):
        path = tmp_path / sub
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config, name, path)
    return tmp_path


class FakeTokenizer:
    """One token per word or punctuation mark; no download."""

    def __call__(self, text, add_special_tokens=False, verbose=False, return_offsets_mapping=False):
        spans = [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}


@pytest.fixture
def fake_tokenizer(monkeypatch):
    pytest.importorskip("transformers")
    from context import tokens

    monkeypatch.setattr(tokens, "_tok", lambda: FakeTokenizer())


class GitRepo:
    """A work tree whose commits are pushed to a bare clone repos/<project>.git."""

    def __init__(self, work: Path, bare: Path):
        self.work, self.bare = work, bare
        work.mkdir(parents=True)
        self.git("init", "-q", "-b", "trunk")
        self.git("config", "core.autocrlf", "false")
        subprocess.run(["git", "init", "-q", "--bare", "-b", "trunk", str(bare)], check=True)

    def git(self, *args, env=None) -> str:
        r = subprocess.run(["git", "-C", str(self.work), *args], capture_output=True, env={**os.environ, **(env or {})})
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
        return r.stdout.decode("utf-8", "replace").strip()

    def commit(self, message: str, files: dict[str, str | None], when: str, author: str = "Ann") -> str:
        """Write (or, with None, delete) files, commit at `when`, push, and return the commit id."""
        for path, text in files.items():
            target = self.work / path
            if text is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf-8"))
        self.git("add", "-A")
        who = {"GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": f"{author}@example.org", "GIT_AUTHOR_DATE": when,
               "GIT_COMMITTER_NAME": author, "GIT_COMMITTER_EMAIL": f"{author}@example.org", "GIT_COMMITTER_DATE": when}
        self.git("commit", "-q", "-m", message, env=who)
        self.push()
        return self.git("rev-parse", "HEAD")

    def push(self):
        self.git("push", "-q", "--force", str(self.bare), "--all")

    def diff(self, base: str, head: str) -> str:
        r = subprocess.run(["git", "-C", str(self.work), "diff", base, head], capture_output=True, check=True)
        return r.stdout.decode("utf-8", "replace")


@pytest.fixture
def git_repo(data_dirs):
    from reopen_data import repos

    repos._INDEX.clear()
    yield lambda project="hadoop": GitRepo(data_dirs / f"work_{project}", data_dirs / "repos" / f"{project}.git")
    repos._INDEX.clear()


STORE = """package app;

public class Store {
    protected int size;

    public void put(String key) {
        size = size + 1;
    }

    public int get(String key) {
        return size;
    }

    public int get(String key, int fallback) {
        return fallback;
    }
}
"""
STORE_FIXED = STORE.replace("        size = size + 1;\n",
                            "        if (key == null) {\n            throw new IllegalArgumentException(\"key\");\n"
                            "        }\n        size = size + 1;\n")
CLIENT = """package app;
\f
public class Client {
    private Store store;

    void sendHeartbeat(String name) {
        store.put(name); // form feed here: \f
    }

    void unrelated() {
        // store.put(name) in a comment is not a call
        int x = 1;
    }
}
"""
DISK = """package app;

public class DiskStore extends Store {
    @Override
    public void put(String key) {
        size = size + 2;
    }
}
"""
TEST = """package app;

public class StoreTest {
    public void testPut() {
        Store store = new Store();
        store.put("a");
    }
}
"""
UMLAUT = """package app;

public class Groesse {
    void measure(Store store) {
        store.put("breite");
    }
}
"""
JAVA = "src/main/java/app/"


@pytest.fixture
def java_project(git_repo):
    """Store.put() starts to throw; four unmodified files use or override it."""
    repo = git_repo("hadoop")
    base = repo.commit("Add the store", {
        JAVA + "Store.java": STORE, JAVA + "Client.java": CLIENT, JAVA + "DiskStore.java": DISK,
        JAVA + "Größe.java": UMLAUT, "src/test/java/app/StoreTest.java": TEST,
        "README.md": "Store things.\n"}, "2021-01-01T10:00:00+00:00")
    head = repo.commit("HADOOP-100. Reject null keys", {JAVA + "Store.java": STORE_FIXED},
                       "2021-03-01T10:00:00+00:00")
    return SimpleNamespace(repo=repo, base=base, head=head, diff=repo.diff(base, head))


@pytest.fixture
def java_record(java_project):
    """A row of data/processed/hadoop.jsonl for that change."""
    return {
        "project": "hadoop", "issue_id": "1", "key": "HADOOP-100", "t_star": "2021-03-01T10:00:00+00:00",
        "fix_kind": "pr", "exclude_reason": None,
        "label": {"reopened": True, "reopens": [{"time": "2021-03-05T10:00:00+00:00", "admin_hints": []}],
                  "closure_time": "2021-03-02T10:00:00+00:00", "fix_time": "2021-03-02T10:00:00+00:00"},
        "inputs": {
            "summary": "HADOOP-100: heartbeat fails with a null name", "issuetype": "Bug", "priority": "Major",
            "labels": ["store"], "components": ["common"], "affects_versions": ["3.3.0"],
            "description": "h2. Steps\nSend a heartbeat without a name. See HDFS-7 and [~jane.q.doe].\n"
                           "{code:java}\nclient.sendHeartbeat(null);\n{code}\n"
                           "java.lang.NullPointerException\n\tat org.apache.hadoop.app.Client.sendHeartbeat(Client.java:7)\n",
            "created": "2021-02-01T10:00:00.000+0000", "reporter": "Rita Reporter",
            "comments": [{"author": "Carl Commenter", "created": "2021-02-02T10:00:00.000+0000",
                          "body": "Rita Reporter is right, the client never checks the name."},
                         {"author": "HBase QA", "created": "2021-02-03T10:00:00.000+0000", "body": "-1 overall"}],
            "patch": {"kind": "pr", "number": 4321, "author": "pat", "title": "HADOOP-100. Reject null keys",
                      "body": "<!-- template text -->\nFixes HADOOP-100, see #4321.", "diff": java_project.diff,
                      "files": [JAVA + "Store.java"], "diff_truncated": False,
                      "base_sha": java_project.base, "head_sha": java_project.head,
                      "created_at": "2021-03-01T10:00:00+00:00"},
            "prior_prs": [{"title": "HADOOP-100 first try", "merged_by_t_star": False, "closed_by_t_star": True}],
            "review": {"fetched": True, "comments": [
                {"author": "hadoop-yetus", "created_at": "2021-02-20T10:00:00Z",
                 "body": ":broken_heart: **-1 overall**\n| Vote | Subsystem |\n"
                         "| -1 :x: |  unit  |  9m  | [log](x) |  hadoop-common in the patch failed.  |\n"},
                {"author": "pat", "created_at": "2021-02-21T10:00:00Z", "body": "Thanks Carl Commenter, see HADOOP-100."}],
                "reviews": [
                {"author": "Rev Iewer", "state": "CHANGES_REQUESTED", "submitted_at": "2021-02-20T11:00:00Z",
                 "body": "What about an empty name?"},
                {"author": "Rev Iewer", "state": "COMMENTED", "submitted_at": "2021-02-20T11:00:00Z", "body": ""},
                {"author": "Rev Iewer", "state": "APPROVED", "submitted_at": "2021-02-22T10:00:00Z", "body": ""}],
                "review_comments": [{"author": "Rev Iewer", "created_at": "2021-02-20T11:00:01Z",
                                     "body": "Null check here?", "path": "src/Store.java", "line": 12}]},
        },
    }
