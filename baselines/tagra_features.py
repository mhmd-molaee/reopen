"""Baseline B1 features: the 20 JIRA features of Tagra et al. (EMSE 2022, Table 1),
recomputed at t* (fix submission) instead of at the first closure.

Tagra et al. compute work-habit and bug-fix features at the bug's first closure and
use "all the comments before the first reopening". Our prediction point is earlier
(t* = the fix is submitted, before review), so every feature is taken as of t*:

  paper feature              ours (as of t*)
  -------------------------  ----------------------------------------------------------
  Time / Weekday / Month day  timestamp of t* (UTC) instead of the first closure
  / Month / Day of year
  Component                   Jira components at t* (multi-valued -> multi-hot);
                              VS Code has none: its labels at t* stand in (feature areas)
  Priority                    Jira priority at t*, ordinal 1 (Trivial) .. 5 (Blocker);
                              VS Code has no priority (column left empty -> dropped)
  Description size / text     description as of t* (rolled back through edit history)
  Number of comments, Comment human comments posted up to t* (bot comments dropped by
  size, Comment text          reopen_data.bots, as in the LLM systems' snapshot)
  Priority changed            a priority change in the changelog up to t* (Jira only)
  Time days                   days from issue creation to t* ("time to fix submission")
  Last status                 status at t* (Jira, rolled back); VS Code open/closed at t*
  Number of files in the fix  files changed by the patch as submitted at t*
  Reporter name               reporter
  Fixer (assignee) name       Jira: assignee at t* (rolled back); VS Code: the patch author
                              (PR author, or for direct commits the account that closed
                              the issue via that commit, else the git author name)
  Reporter experience         bugs (issuetype Bug) the reporter filed before this issue
  Fixer experience            Jira: bugs assigned to the fixer that were resolved before t*;
                              VS Code: earlier fixes in our data by the same patch author
                              that landed before t*

Experience counts use the full Jira roster (`python -m reopen_data roster`) when it is
there; otherwise only the issues in data/raw/ (Fixed bugs since 2020: undercounts).
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
import re
from collections import defaultdict
from datetime import datetime

import pandas as pd

from reopen_data import bots, config, repos
from reopen_data.build import jira_field_at, ts
from reopen_data.fetch import load_raw

log = logging.getLogger(__name__)

PRIORITY_ORDINAL = {"Trivial": 1, "Minor": 2, "Low": 2, "Normal": 3, "Major": 3, "Medium": 3,
                    "Critical": 4, "High": 4, "Urgent": 4, "Blocker": 5}
ID_COLS = ["project", "issue_id", "key", "issuetype", "fix_kind", "t_star", "fix_time", "closure_time", "label"]
NUMERIC = ["month_day", "month", "day_of_year", "priority", "description_size", "n_comments", "comment_size",
           "priority_changed", "time_days", "n_files", "reporter_experience", "fixer_experience"]
CYCLIC = ["weekday_sin", "weekday_cos"]
CATEGORICAL = ["time_of_day", "last_status", "reporter", "fixer"]
MULTI = ["component"]
TEXT = ["description_text", "comment_text"]

WORD_RE = re.compile(r"\w+")


def n_words(s: str | None) -> int:
    return len(WORD_RE.findall(s or ""))


def time_of_day(h: int) -> str:
    return "night" if h < 6 else "morning" if h < 12 else "afternoon" if h < 18 else "evening"


def _work_habits(t: datetime) -> dict:
    import math
    wd = t.weekday()
    return {"time_of_day": time_of_day(t.hour), "weekday": wd,
            "weekday_sin": math.sin(2 * math.pi * wd / 7), "weekday_cos": math.cos(2 * math.pi * wd / 7),
            "month_day": t.day, "month": t.month, "day_of_year": t.timetuple().tm_yday}


class Counter:
    """person -> sorted event times; count(person, before) = events strictly before."""

    def __init__(self):
        self._t: dict[str, list[datetime]] = defaultdict(list)

    def add(self, person, t):
        if person and t:
            self._t[person].append(t)

    def freeze(self):
        for v in self._t.values():
            v.sort()
        return self

    def count(self, person, before: datetime) -> int:
        return bisect.bisect_left(self._t.get(person, []), before) if person else 0


# ======================================================================= experience sources
def _jira_experience(project) -> tuple[Counter, Counter, str]:
    roster = config.ROSTER_DIR / f"{project.name}.jsonl"
    reported, resolved = Counter(), Counter()
    if roster.exists():
        rows = [json.loads(l) for l in open(roster, encoding="utf-8")]
        source = "roster"
    else:
        log.warning("%s: no roster (run `python -m reopen_data roster %s`); experience from data/raw only",
                    project.name, project.name)
        rows = []
        for f in (config.RAW_DIR / project.name).glob("*.json"):
            rec = json.load(open(f, encoding="utf-8"))
            if "issue" in rec:
                i = rec["issue"]
                rows.append({k: i.get(k) for k in ("issuetype", "reporter", "assignee", "created", "resolutiondate")})
        source = "raw_only"
    for r in rows:
        if r.get("issuetype") != "Bug":
            continue
        reported.add(r.get("reporter"), ts(r.get("created")))
        resolved.add(r.get("assignee"), ts(r.get("resolutiondate")))
    return reported.freeze(), resolved.freeze(), source


def _vscode_reported() -> Counter:
    c = Counter()
    for f in (config.RAW_DIR / "vscode").glob("*.json"):
        rec = json.load(open(f, encoding="utf-8"))
        if "issue" in rec:
            c.add(rec["issue"].get("author"), ts(rec["issue"].get("created_at")))
    return c.freeze()


# ======================================================================= per-issue features
def _common(ex: dict) -> dict:
    inp, lab = ex["inputs"], ex["label"]
    t = ts(ex["t_star"])
    comments = bots.human_comments(inp["comments"])
    patch = inp["patch"] or {}
    row = {"project": ex["project"], "issue_id": ex["issue_id"], "key": ex["key"],
           "issuetype": inp.get("issuetype"), "fix_kind": ex["fix_kind"],
           "t_star": t, "fix_time": ts(lab["fix_time"]), "closure_time": ts(lab["closure_time"]),
           "label": int(lab["reopened"])}
    row.update(_work_habits(t))
    row.update({
        "description_size": n_words(inp["description"]),
        "description_text": inp["description"] or "",
        "n_comments": len(comments),
        "comment_size": sum(n_words(c["body"]) for c in comments),
        "comment_text": "\n".join(c["body"] or "" for c in comments),
        "time_days": (t - ts(inp["created"])).total_seconds() / 86400,
        "n_files": len(patch.get("files") or []),
        "reporter": inp["reporter"] or "unknown",
    })
    return row


def _jira_row(ex: dict, raw: dict, reported: Counter, resolved: Counter) -> dict:
    issue = raw["issue"]
    t = ts(ex["t_star"])
    row = _common(ex)
    fixer = jira_field_at(issue, "assignee", t, issue.get("assignee"))
    row.update({
        "component": "|".join(ex["inputs"]["components"]),
        "priority": PRIORITY_ORDINAL.get(ex["inputs"]["priority"]),
        "priority_changed": int(any(ts(h["created"]) <= t and any(i["field"] == "priority" for i in h["items"])
                                    for h in issue["changelog"])),
        "last_status": jira_field_at(issue, "status", t, issue["status"]) or "unknown",
        "fixer": fixer or "unassigned",
        "reporter_experience": reported.count(issue.get("reporter"), ts(issue["created"])),
        "fixer_experience": resolved.count(fixer, t) if fixer else 0,
    })
    return row


def _vscode_fixer(ex: dict, raw: dict, project) -> str:
    patch = ex["inputs"]["patch"] or {}
    if patch.get("kind") == "pr" and patch.get("author"):
        return patch["author"]
    sha = patch.get("sha")
    for e in raw["issue"]["timeline"]:
        if e["event"] == "closed" and sha and e.get("commit_id") == sha and e.get("actor"):
            return e["actor"]
    if sha and repos.has_repo(project):
        name = repos.git(project, "show", "-s", "--format=%an", sha, check=False).strip()
        if name:
            return name
    return "unknown"


def _vscode_row(ex: dict, raw: dict, reported: Counter, project) -> dict:
    t = ts(ex["t_star"])
    row = _common(ex)
    state = "open"
    for e in raw["issue"]["timeline"]:
        et = ts(e.get("created_at"))
        if et and et > t:
            break
        if e["event"] == "closed":
            state = "closed"
        elif e["event"] == "reopened":
            state = "reopened"
    row.update({
        "component": "|".join(ex["inputs"]["labels"]),
        "priority": None,
        "priority_changed": None,
        "last_status": state,
        "fixer": _vscode_fixer(ex, raw, project),
        "reporter_experience": reported.count(ex["inputs"]["reporter"], ts(ex["inputs"]["created"])),
    })
    return row


def build_features(project_name: str) -> pd.DataFrame:
    project = config.PROJECTS[project_name]
    rows = []
    if project.tracker == "jira":
        reported, resolved, source = _jira_experience(project)
    else:
        reported, resolved, source = _vscode_reported(), None, "raw"
    with open(config.PROCESSED_DIR / f"{project.name}.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            if ex["exclude_reason"]:
                continue
            raw = load_raw(project, ex["issue_id"])
            if project.tracker == "jira":
                rows.append(_jira_row(ex, raw, reported, resolved))
            else:
                rows.append(_vscode_row(ex, raw, reported, project))
    df = pd.DataFrame(rows).sort_values("t_star").reset_index(drop=True)
    if project.tracker != "jira":  # earlier fixes by the same patch author that had landed by t*
        fixes = Counter()
        for fx, ft in zip(df["fixer"], df["fix_time"]):
            fixes.add(fx, ft)
        fixes.freeze()
        df["fixer_experience"] = [fixes.count(fx, t) if fx != "unknown" else 0
                                  for fx, t in zip(df["fixer"], df["t_star"])]
    df.attrs["experience_source"] = source
    log.info("%s: %d instances, %d positives, experience from %s", project.name, len(df), df["label"].sum(), source)
    return df


def features_path(project_name: str):
    return config.FEATURES_DIR / f"tagra_{project_name}.pkl"


def load_features(project_name: str, rebuild: bool = False) -> pd.DataFrame:
    p = features_path(project_name)
    if p.exists() and not rebuild:
        return pd.read_pickle(p)
    df = build_features(project_name)
    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(p)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the Tagra et al. feature table (as of t*)")
    ap.add_argument("project", nargs="+")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    names = list(config.PROJECTS) if a.project == ["all"] else a.project
    for n in names:
        df = load_features(n, rebuild=True)
        print(n, len(df), "instances,", int(df["label"].sum()), "positives ->", features_path(n))


if __name__ == "__main__":
    main()
