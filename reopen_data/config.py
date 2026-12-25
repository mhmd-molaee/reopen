"""Paths, credentials and the project registry for the data fetchers."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Credentials live in reopen_data/local_settings.py (gitignored; copy
# local_settings.example.py) or in the GITHUB_TOKEN / JIRA_TOKEN environment
# variables. Never write a token into this file.
#
# GitHub: a personal access token (no scopes needed for public repos). Without
# one GitHub allows only 60 requests per hour.
# Jira: optional Apache Jira Personal Access Token; anonymous access works. It
# does NOT bypass Apache Infra's per-IP blocking, and it does not by itself
# raise the request rate (see HOST_MIN_INTERVAL).
# ---------------------------------------------------------------------------
try:
    from .local_settings import GITHUB_TOKEN  # type: ignore[attr-defined]
except ImportError:
    GITHUB_TOKEN = ""
try:
    from .local_settings import JIRA_TOKEN  # type: ignore[attr-defined]
except ImportError:
    JIRA_TOKEN = ""


def github_token() -> str:
    return GITHUB_TOKEN or os.environ.get("GITHUB_TOKEN", "")


def jira_token() -> str:
    return JIRA_TOKEN or os.environ.get("JIRA_TOKEN", "")


ROOT = Path(__file__).resolve().parent.parent
GITBUGS_DIR = ROOT / "gitbugs"
DATA_DIR = ROOT / "data"                    # issue/PR data (raw + processed)
RAW_DIR = DATA_DIR / "raw"                  # one JSON per issue, as fetched
SUBMISSION_DIR = DATA_DIR / "raw_submission"  # per issue: fix PRs as they were when opened (GraphQL)
PROCESSED_DIR = DATA_DIR / "processed"      # labelled, leakage-filtered JSONL
ROSTER_DIR = DATA_DIR / "raw_roster"        # per Jira project: every issue's reporter/assignee/dates
FEATURES_DIR = DATA_DIR / "features"        # baseline feature tables (baselines/)
REPOS_DIR = Path(os.environ.get("REOPEN_REPOS_DIR", ROOT / "repos"))  # bare git clones for RAG

JIRA_API = "https://issues.apache.org/jira/rest/api/2"
GITHUB_API = "https://api.github.com"
GITHUB_GRAPHQL = "https://api.github.com/graphql"  # separate 5,000 points/hour budget
USER_AGENT = "bug-reopen-dataset-fetcher"

# Minimum seconds between requests to a host, shared by all threads. Apache
# Infra IP-blocks clients that hit Jira too hard (it did so at ~20 req/s);
# 1 req/s keeps a full Jira crawl at a few hours.
HOST_MIN_INTERVAL = {"issues.apache.org": 1.0}
# How long to wait out an unreachable host (e.g. a temporary IP block) before giving up.
MAX_OUTAGE_SECONDS = 24 * 3600

# Max never-reopened issues per project that get GitHub enrichment (PRs, diffs,
# discussion). Issues with any reopen are always enriched. The pipeline takes
# negatives in a fixed random order (seed 0), so the cap is a uniform random
# sample. Raising it later and re-running just continues down the same order.
MAX_NEGATIVES_ENRICHED = {"spark": 3000}

# Whether the REST fetch also gets each PR's comments, reviews and review
# comments (3 of its 5 calls per PR). Off: with t* at the merge, the fix PR's
# discussion is a model input, and `python -m reopen_data review` gets it in
# GraphQL batches (data/raw_review/), far cheaper. PRs fetched before this
# switch keep their REST copy, for auditing.
FETCH_PR_DISCUSSION = False

# Caps that keep one issue from eating the GitHub budget.
MAX_PRS_PER_ISSUE = 5
MAX_COMMITS_PER_ISSUE = 5
MAX_DIFF_CHARS = 1_000_000


@dataclass(frozen=True)
class Project:
    name: str
    tracker: str            # "jira" or "github"
    csv: str                # path relative to GITBUGS_DIR
    github_repo: str        # owner/name, used for PRs and for cloning
    jira_key: str = ""      # Jira project key, e.g. SPARK

    @property
    def csv_path(self) -> Path:
        return GITBUGS_DIR / self.csv


PROJECTS: dict[str, Project] = {
    "spark": Project("spark", "jira", "spark/spark_bugs.csv", "apache/spark", "SPARK"),
    "hbase": Project("hbase", "jira", "hbase/hbase_bugs.csv", "apache/hbase", "HBASE"),
    "hadoop": Project("hadoop", "jira", "hadoop/hadoop_bugs.csv", "apache/hadoop", "HADOOP"),
    "cassandra": Project("cassandra", "jira", "cassandra/cassandra_bugs.csv", "apache/cassandra", "CASSANDRA"),
    "vscode": Project("vscode", "github", "ms_vscode_bugs/vscode_bugs.csv", "microsoft/vscode"),
}

# Jira statuses that mean "closed"; leaving one of them is a reopen.
JIRA_CLOSED_STATUSES = {"Resolved", "Closed", "Done"}
# Resolutions that mean the bug was actually fixed. Reopens that follow any
# other resolution (Duplicate, Invalid, Won't Fix, ...) are not counted.
FIX_RESOLUTIONS = {"Fixed", "Done", "Resolved", "Implemented", "completed"}
