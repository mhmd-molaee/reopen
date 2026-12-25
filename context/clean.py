"""Stage 1a: bug report and comments in one dialect, without bots, names or
noisy stack traces."""
from __future__ import annotations

import re

from reopen_data import config
from reopen_data.bots import ci_summary, is_bot

PACKAGES = {
    "spark": ("org.apache.spark", "pyspark"),
    "hbase": ("org.apache.hadoop.hbase",),
    "hadoop": ("org.apache.hadoop",),
    "cassandra": ("org.apache.cassandra",),
    "vscode": ("vs/", "src/vs", "extensions/"),
}

MAX_BLOCK_LINES = 40

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
MENTION = re.compile(r"(?<![\w/@.])@([A-Za-z][\w-]{1,38})")
# javadoc tags and common annotations, not people
TAGS = {"param", "return", "returns", "throws", "exception", "link", "linkplain", "see", "since", "deprecated",
        "code", "inheritdoc", "override", "author", "version", "value", "literal", "nullable", "nonnull",
        "test", "before", "after", "ignore", "suppresswarnings", "visiblefortesting", "interfaceaudience",
        "interfacestability", "functionalinterface", "safevarargs", "jsonignore", "jsonproperty", "inject",
        "beforeclass", "afterclass", "beforeeach", "aftereach", "parameterized", "rule", "classrule", "types"}

JAVA_FRAME = re.compile(r"^[>\s]*at\s+([\w$.<>/]+)\.([\w$<>]+)\((.*)\)\s*$")
JS_FRAME = re.compile(r"^[>\s]*at\s+(?:(\S+)\s+)?\(?([^()\s]+):(\d+):\d+\)?\s*$")
PY_FRAME = re.compile(r'^[>\s]*File "([^"]+)", line (\d+), in (\S+)')
SCALA_ERR = re.compile(r"^\s*(?:Caused by:\s*)?([\w$.]+(?:Exception|Error|Throwable))\b")


# Jira projects whose keys appear in the reports. A closed list, so that UTF-8, SHA-256 or JDK-8 stay as they are.
JIRA_KEYS = ("SPARK", "HBASE", "HADOOP", "CASSANDRA", "HDFS", "YARN", "MAPREDUCE", "HDDS", "HIVE", "TEZ", "IMPALA",
             "PHOENIX", "ZOOKEEPER", "CURATOR", "PARQUET", "ARROW", "ORC", "AVRO", "KAFKA", "FLINK", "YETUS", "INFRA",
             "THRIFT", "CALCITE")
# Upper case only, and no version after it: "spark-3.4.1" and "hadoop-2" are releases, not issues.
JIRA_ID = re.compile(rf"\b(?:{'|'.join(JIRA_KEYS)})-\d+\b(?!\.\d)")
GH_URL = re.compile(r"https?://github\.com/([\w.-]+/[\w.-]+)/(issues|pull)/(\d+)(?:[/#?][\w/#?=&-]*)?", re.I)
GH_COMMIT = re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+/commit/([0-9a-f]{7,40})\b", re.I)
GH_REF = re.compile(r"(?<![\w/&#])#([1-9]\d{2,5})\b(?![-\w])")
SHA = re.compile(r"(?<![\w-])[0-9a-f]{40}(?![\w-])")


class IdMasker:
    """Hides which public issue this is (paper Section 4.2.2): the issue itself becomes ISSUE-X and
    its fix PR PR-Y; other issues, PRs and commits become ISSUE-k, PR-k and COMMIT-k."""

    def __init__(self, project: str, key: str, pr: int | None = None):
        self.repo = config.PROJECTS[project].github_repo.lower()
        self.github = config.PROJECTS[project].tracker == "github"
        self.own = key.lstrip("#").upper()
        self.pr = str(pr) if pr else None
        # "CASSANDRA-19708_ci.html" and "fix#171379" name the issue as well, so \b is not enough
        self.own_re = (re.compile(rf"([\w.-]+/[\w.-]+)?(?<![&/])#{self.own}(?!\w)") if self.github else
                       re.compile(rf"(?<![A-Za-z0-9]){re.escape(self.own)}(?!\d|\.\d)", re.I))
        self.seen: dict[str, dict[str, str]] = {"ISSUE": {}, "PR": {}, "COMMIT": {}}

    def _alias(self, kind: str, value: str) -> str:
        ids = self.seen[kind]
        return ids.setdefault(value.lower(), f"{kind}-{len(ids) + 1}")

    def _number(self, n: str, pull: bool, repo: str | None = None) -> str:
        repo = (repo or self.repo).lower()
        if repo == self.repo:
            if self.github and n == self.own:
                return "ISSUE-X"
            if n == self.pr:
                return "PR-Y"
            if f"pr {n}" in self.seen["PR"]:
                pull = True
            return self._alias("PR", f"pr {n}") if pull else self._alias("ISSUE", f"issue {n}")
        return self._alias("PR" if pull else "ISSUE", f"{repo} {n}")

    def _ref(self, m: re.Match) -> str:
        n = m.group(1)
        if len(set(n)) == 1 and n not in (self.own, self.pr):       # "#333" or "#111111" is a colour
            return m.group(0)
        return self._number(n, pull=not self.github)   # Jira projects use "#N" for pull requests only

    def text(self, s: str) -> str:
        s = GH_URL.sub(lambda m: self._number(m.group(3), m.group(2).lower() == "pull", m.group(1)), s)
        s = GH_COMMIT.sub(lambda m: self._alias("COMMIT", m.group(1)[:7]), s)
        s = JIRA_ID.sub(lambda m: self._alias("ISSUE", m.group(0)), self.code(s))
        s = SHA.sub(lambda m: self._alias("COMMIT", m.group(0)[:7]), s)
        parts = s.split("```")          # "#123456" in code is a colour or a constant, not a reference
        for i in range(0, len(parts), 2):
            parts[i] = GH_REF.sub(self._ref, parts[i])
        return "```".join(parts)

    def code(self, s: str) -> str:
        """Diffs and retrieved code keep everything but the issue's own key (tests are named after it)."""
        if not self.github:
            return self.own_re.sub("ISSUE-X", s)
        if len(self.own) < 4:           # "#12" in code is rarely an issue
            return s
        return self.own_re.sub(lambda m: "ISSUE-X" if (m.group(1) or self.repo).lower() == self.repo else m.group(0), s)


class Masker:
    """Replaces people's names with USER1, USER2, ... consistently within a bug.

    Names from the tracker's own fields are replaced wherever they stand as a word. A name known
    only from a mention is replaced only in mentions: one HBase developer's account is "stack",
    and "stack trace" must survive "[~stack]"."""

    def __init__(self):
        self.ids: dict[str, str] = {}
        self.plain: set[str] = set()

    def __call__(self, name: str | None, plain: bool = True) -> str:
        if not name:
            return "USER?"
        key = name.lower()
        if plain:
            self.plain.add(key)
        if key not in self.ids:
            self.ids[key] = f"USER{len(self.ids) + 1}"
        return self.ids[key]

    def text(self, s: str) -> str:
        for name, alias in sorted(self.ids.items(), key=lambda kv: -len(kv[0])):
            if len(name) < 3 or name not in self.plain:
                continue
            s = re.sub(rf"(?i)(?<![\w.])@?\[?~?{re.escape(name)}\]?(?![\w])", alias, s)
        # people who never commented: @handles and emails, outside code blocks
        parts = s.split("```")
        for i in range(0, len(parts), 2):
            parts[i] = EMAIL.sub(lambda m: self(m.group(0), plain=False), parts[i])
            parts[i] = MENTION.sub(
                lambda m: m.group(0) if m.group(1).lower() in TAGS else self(m.group(1), plain=False), parts[i])
        return "```".join(parts)


def jira_to_md(s: str) -> str:
    s = s.replace("\r\n", "\n")
    s = re.sub(r"\{code(?::([\w#+-]+))?[^}]*\}(.*?)\{code\}",
               lambda m: f"\n```{(m.group(1) or '').lower()}\n{m.group(2).strip(chr(10))}\n```\n", s, flags=re.S)
    s = re.sub(r"\{noformat[^}]*\}(.*?)\{noformat\}", lambda m: f"\n```\n{m.group(1).strip(chr(10))}\n```\n", s, flags=re.S)
    s = re.sub(r"\{quote\}(.*?)\{quote\}",
               lambda m: "\n".join("> " + l for l in m.group(1).strip().split("\n")), s, flags=re.S)
    s = re.sub(r"^h([1-6])\.\s*", lambda m: "#" * int(m.group(1)) + " ", s, flags=re.M)
    s = re.sub(r"\{\{(.+?)\}\}", r"`\1`", s)
    s = re.sub(r"\[([^|\]\n]+)\|([^\]\n]+)\]", r"[\1](\2)", s)
    s = re.sub(r"\[~([\w.@-]+)\]", r"@\1", s)
    s = re.sub(r"\{color(:[^}]*)?\}", "", s)
    s = re.sub(r"!([\w./-]+\.(?:png|jpg|jpeg|gif))(\|[^!]*)?!", r"[image: \1]", s)
    return s


def frame(line: str):
    """(file or class, function) for a stack-trace line, else None."""
    if m := JAVA_FRAME.match(line):
        return m.group(1), m.group(2)
    if m := PY_FRAME.match(line):
        return m.group(1), m.group(3)
    if m := JS_FRAME.match(line):
        return m.group(2), m.group(1) or ""
    return None


def strip_template(s: str) -> str:
    """GitHub issue and PR templates leave instructions in HTML comments."""
    return re.sub(r"<!--.*?-->", "", s, flags=re.S)


def trim_traces(s: str, project: str, frames: list) -> str:
    """Keep the project's own frames and the first frame of each trace; count the rest."""
    own = PACKAGES[project]
    out, dropped, first = [], 0, True
    for line in s.split("\n"):
        f = frame(line)
        if f is None:
            if dropped:
                out.append(f"    ... {dropped} library frames omitted")
                dropped = 0
            first = True
            out.append(line)
            continue
        if first or any(p in f[0] for p in own):
            out.append(line)
            if any(p in f[0] for p in own):
                frames.append(f)
        else:
            dropped += 1
        first = False
    if dropped:
        out.append(f"    ... {dropped} library frames omitted")
    return "\n".join(out)


def trim_blocks(s: str) -> str:
    """Long code/log blocks keep their head and tail."""
    def cut(m):
        body = m.group(2).split("\n")
        if len(body) <= MAX_BLOCK_LINES:
            return m.group(0)
        keep = body[:25] + [f"... {len(body) - 35} lines omitted ..."] + body[-10:]
        return f"```{m.group(1)}\n" + "\n".join(keep) + "\n```"
    return re.sub(r"```(\w*)\n(.*?)\n```", cut, s, flags=re.S)


def clean_text(s: str | None, project: str, mask: Masker, frames: list, ids: IdMasker,
               jira: bool | None = None) -> str:
    """`jira`: the text is Jira markup (default: every project but VS Code); PR discussion is markdown."""
    if not s:
        return ""
    if project != "vscode" if jira is None else jira:
        # before the markup conversion: a user name may hold dots, which @mentions do not allow
        s = re.sub(r"\[~(?:accountid:)?([^\]\n]+)\]", lambda m: mask(m.group(1), plain=False), s)
        s = jira_to_md(s)
    s = s.replace("\r\n", "\n").replace("\xa0", " ")
    s = strip_template(s)
    s = trim_traces(s, project, frames)
    s = trim_blocks(s)
    s = mask.text(ids.text(s))
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def clean_patch_text(s: str | None, mask: Masker, ids: IdMasker) -> str:
    """Title or description of a pull request, or a commit message."""
    s = strip_template((s or "").replace("\r\n", "\n"))
    return re.sub(r"\n{3,}", "\n\n", mask.text(ids.text(s))).strip()


CI_REPORTS = 3
REVIEW_STATE = {"APPROVED": "approved", "CHANGES_REQUESTED": "requested changes", "DISMISSED": "review dismissed",
                "COMMENTED": "review"}


def clean_review(record: dict, mask: Masker, ids: IdMasker) -> tuple[list[dict], int]:
    """The fix PR's discussion before t* (inputs.review), oldest first, without bots: conversation
    comments, review verdicts and inline comments on code. Returns (items, number of bot items)."""
    rv = record["inputs"].get("review") or {}
    raw = [("comment", c.get("created_at"), c, None) for c in rv.get("comments") or []]
    raw += [("review", r.get("submitted_at"), r, None) for r in rv.get("reviews") or []]
    raw += [("inline", c.get("created_at"), c, f"{c.get('path')}:{c.get('line')}" if c.get("line") else c.get("path"))
            for c in rv.get("review_comments") or []]
    items, bots, ci = [], 0, []
    for kind, when, x, where in sorted(raw, key=lambda r: r[1] or ""):
        if is_bot(x.get("author"), x.get("body")):
            bots += 1
            line = ci_summary(x.get("author"), x.get("body")) if kind == "comment" else None
            if line:
                ci.append({"author": "CI", "created": when, "kind": "CI report", "where": None, "body": line})
            continue
        body = clean_text(x.get("body"), record["project"], mask, [], ids, jira=False)
        if kind == "review":
            if not body and x.get("state") == "COMMENTED":
                continue  # the container of inline comments, listed on their own
            kind = REVIEW_STATE.get(x.get("state"), "review")
        elif not body:
            continue
        items.append({"author": mask(x.get("author")), "created": when, "kind": kind, "where": where, "body": body})
    # The last CI reports before the merge (HBase posts three per run: general checks, JDK 8, JDK 11).
    items += ci[-CI_REPORTS:]
    items.sort(key=lambda x: x["created"] or "")
    return items, bots


def clean_bug(record: dict) -> dict:
    """Bug report, human comments before t*, and stack frames for retrieval queries."""
    project, inp = record["project"], record["inputs"]
    mask = Masker()
    mask(inp.get("reporter"))
    comments = [c for c in inp.get("comments") or [] if not is_bot(c.get("author"), c.get("body"))]
    for c in comments:
        mask(c.get("author"))
    patch = inp["patch"]
    if patch.get("author"):
        mask(patch["author"])
    ids = IdMasker(project, record["key"], patch.get("number"))

    frames: list = []
    bug = {
        "summary": mask.text(ids.text(inp.get("summary") or "")),
        "description": clean_text(inp.get("description"), project, mask, frames, ids),
        "type": inp.get("issuetype"),
        "priority": inp.get("priority"),
        "labels": inp.get("labels") or [],
        "components": inp.get("components") or [],
        "affects_versions": inp.get("affects_versions") or [],
        "created": inp.get("created"),
        "reporter": mask(inp.get("reporter")),
    }
    out_comments = [{"author": mask(c.get("author")), "created": c.get("created"),
                     "body": clean_text(c.get("body"), project, mask, frames, ids)} for c in comments]
    prior = [{"title": clean_patch_text(p.get("title"), mask, ids),
              "state": "merged" if p.get("merged_by_t_star") else "closed" if p.get("closed_by_t_star") else "open"}
             for p in inp.get("prior_prs") or []]
    review, review_bots = clean_review(record, mask, ids)
    return {"bug": bug, "comments": out_comments, "prior_prs": prior, "review": review,
            "n_review_bot_items": review_bots,
            "frames": list(dict.fromkeys(frames)),      # top of the trace first
            "masker": mask, "ids": ids,
            "n_bot_comments": len(inp.get("comments") or []) - len(comments)}
