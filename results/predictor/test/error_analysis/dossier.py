"""Print the post-fix evidence for one or more issues, to check labels by hand.

usage: python results/predictor/test/error_analysis/dossier.py <project> KEY [KEY ...]
Shows: Jira status changes and human comments after t* (or GitHub timeline for VS Code), issue links,
linked PRs (title, merged), and commits in the local clone whose message names the issue,
with full messages for reverts.
"""
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path[:0] = ["."]
from reopen_data import bots  # noqa: E402

project, keys = sys.argv[1], sys.argv[2:]
proc = {}
for line in open(f"data/processed/{project}.jsonl", encoding="utf-8"):
    r = json.loads(line)
    proc[str(r["key"]).lstrip("#")] = r
ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00").replace("+0000", "+00:00"))


def git(*a):
    return subprocess.run(["git", "--git-dir", f"repos/{project}.git", *a], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def short(s, n):
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[:n] + " ..."


for key in keys:
    key = key.lstrip("#")
    p = proc[key]
    tstar = ts(p["t_star"])
    raw = json.load(open(f"data/raw/{project}/{p['issue_id']}.json", encoding="utf-8"))
    print("=" * 100)
    print(key, p["url"], "t*", p["t_star"], "| fix", (p["inputs"] or {}).get("patch", {}).get("url"))
    lab = p["label"]
    print("label: reopened", lab["reopened"], "| status", lab.get("reopened_status"), "| caused_later",
          lab.get("caused_later"))
    if raw.get("tracker") == "jira":
        iss = raw["issue"]
        for ch in iss["changelog"]:
            if ts(ch["created"]) < tstar:
                continue
            for it in ch["items"]:
                if it["field"] in ("status", "Link"):
                    print(f"  CHANGE {ch['created'][:16]} {ch['author']}: {it['field']} "
                          f"{short(it.get('from'), 60)} -> {short(it.get('to'), 80)}")
        for c in iss["comments"]:
            if ts(c["created"]) >= tstar and not bots.is_bot(c["author"], c["body"]):
                print(f"  COMMENT {c['created'][:16]} {c['author']}: {short(c['body'], 700)}")
        for l in iss.get("issuelinks") or []:
            print("  LINK", short(json.dumps(l), 200))
        for pr in raw.get("prs") or []:
            print(f"  PR #{pr.get('number')} {short(pr.get('title'), 100)} | created {str(pr.get('created_at'))[:10]}"
                  f" merged {str(pr.get('merged_at'))[:10]} state {pr.get('state')}")
    else:
        for e in raw.get("timeline", []):
            when = e.get("created_at") or ""
            if when and ts(when) < tstar:
                continue
            ev = e["event"]
            if ev in ("reopened", "closed", "labeled", "unlabeled", "cross-referenced", "referenced", "commented"):
                body = e.get("body") or ""
                if ev == "commented" and bots.is_bot(e.get("actor"), body):
                    continue
                src = e.get("source") or {}
                extra = (f" {src.get('repo', '')}#{src.get('number')} {short(src.get('title'), 90)} merged {src.get('merged_at')}"
                         if src else "")
                extra += f" commit {e.get('commit_id', '')[:10]}" if e.get("commit_id") else ""
                extra += f" label {e.get('label')}" if e.get("label") else ""
                print(f"  {ev.upper()} {when[:16]} {e.get('actor')}:{extra} {short(body, 500)}")
    pat = rf"{key}\b" if raw.get("tracker") == "jira" else rf"#{key}\b"
    log = git("log", "--all", "-E", f"--grep={pat}", "--format=%H%x09%cI%x09%s")
    for line in log.splitlines()[:25]:
        sha, when, subj = line.split("\t", 2)
        print(f"  GIT {when[:16]} {sha[:10]} {short(subj, 140)}")
        if subj.lower().startswith("revert"):
            print("     BODY:", short(git("log", "-1", "--format=%b", sha), 700))
