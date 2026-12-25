"""Bot-comment detection (paper Section 4.2.3).

A comment is a bot comment if its author is an automation account or its body is
a message only automation posts. The account list was compiled by inspecting the
50 most frequent commenters of each project in data/raw/ (Nov 2026):

- Jira, by display name: PR mirrors ("ASF GitHub Bot"; Spark's "User 'x' has
  created a pull request" poster, which appears under several display names),
  and CI ("Hudson", "Hadoop QA", "HBase QA").
- GitHub, by login: app accounts end in "[bot]" (e.g. "vscodebot[bot]",
  "github-actions[bot]"). VS Code's triage bots, and the CI accounts that post
  on the fix PRs (SparkQA, Apache-HBase, hadoop-yetus, ...), are plain user
  accounts, so they are listed by name.

The same rule decides the "human comment before t*" statistic and which comments
baseline B1 counts.
"""
from __future__ import annotations

import re

JIRA_BOTS = frozenset({
    "ASF GitHub Bot",
    "Apache Spark",
    "Snoot.io",
    "Ignite TC Bot",
    "GridGain Integration",
    "Hudson",
    "Hadoop QA",
    "HBase QA",
})

GITHUB_BOTS = frozenset({
    "vscode-triage-bot",
    "vscodenpa",
    # On the fix PRs (data/raw_review/, Dec 2026): CI and other automation posting as plain users.
    "SparkQA",            # Spark's Jenkins test reports
    "AmplabJenkins",
    "Apache-HBase",       # HBase's Yetus precommit reports
    "hadoop-yetus",       # Hadoop's Yetus precommit reports
    "msftclas",           # VS Code's contributor-licence check
    "mention-bot",
    "codecov-commenter",
})

# Spark's PR-link mirror, posted under several display names over the years.
BOT_BODY_RE = re.compile(r"^\s*User '[^']+' has created a pull request for this issue:")

# CI accounts whose verdict on an earlier patch is kept as a one-line summary (Section 4.2.3).
CI_ACCOUNTS = frozenset({"Hadoop QA", "HBase QA", "Hudson"})


def is_bot(author: str | None, body: str | None = None) -> bool:
    if author and (author in JIRA_BOTS or author in GITHUB_BOTS or author.endswith("[bot]")):
        return True
    return bool(body and BOT_BODY_RE.match(body))


def human_comments(comments: list[dict]) -> list[dict]:
    """Comments (dicts with "author" and "body") that were not posted by a bot."""
    return [c for c in comments if not is_bot(c.get("author"), c.get("body"))]


# CI accounts that report on the fix PR itself. With t* at the merge, their last verdict before the
# merge is an input, kept as a one-line summary (ci_summary); the report itself is a bot comment.
GITHUB_CI = frozenset({"Apache-HBase", "hadoop-yetus", "SparkQA"})
_YETUS_OVERALL = re.compile(r"\*\*([+-]1) overall\*\*")
_YETUS_FAILED = re.compile(r"^\|\s*-1\s*:x:\s*\|\s*([^|]*?)\s*\|[^\n]*?\|\s*([^|\n]*?)\s*\|\s*$", re.M)
_SPARK_VERDICT = re.compile(r"^\s*\* This patch (?:\*\*)?(.+?)(?:\*\*)?\.?\s*$", re.M)


def ci_summary(author: str | None, body: str | None) -> str | None:
    """One line from a CI report on a PR: the overall vote and what failed. None if it is not one."""
    body = body or ""
    if author in ("Apache-HBase", "hadoop-yetus"):
        overall = _YETUS_OVERALL.search(body)
        if not overall:
            return None
        failed = [f"{name}: {text[:120]}" if text else name for name, text in _YETUS_FAILED.findall(body)]
        return f"{overall.group(1)} overall" + (f"; failed: {'; '.join(failed)}" if failed else "")
    if author == "SparkQA" and "has finished" in body:
        verdicts = [v.strip("*. ") for v in _SPARK_VERDICT.findall(body)]
        verdicts = [v for v in verdicts if not v.startswith(("merges cleanly", "adds"))]
        return "; ".join(f"this patch {v}" for v in verdicts) or None
    return None
