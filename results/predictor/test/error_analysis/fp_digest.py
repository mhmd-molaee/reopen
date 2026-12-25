"""Compact digest of a project's false positives: the model's flag next to what happened after t*.
usage: python results/predictor/test/error_analysis/fp_digest.py <project> [fp|fn|tp] [key ...]"""
import json, re, subprocess, sys
sys.path[:0] = ["."]
import pandas as pd

project = sys.argv[1]
bucket = sys.argv[2] if len(sys.argv) > 2 else "fp"
only = set(sys.argv[3:])
d = pd.read_csv(f"results/predictor/test/error_analysis/{project}_{bucket}.csv", dtype={"key": str})
proc = {str(json.loads(l)["key"]).lstrip("#"): json.loads(l) for l in open(f"data/processed/{project}.jsonl", encoding="utf-8")}
s = lambda x, n: re.sub(r"\s+", " ", str(x))[:n]
jira = project != "vscode"
for r in d.itertuples():
    k = str(r.key).lstrip("#")
    if only and k not in only:
        continue
    p = proc[k]
    t = p["t_star"]
    print("=====", r.key, "|", s(r.summary, 120), "|", r.bug_type, "| trunc", r.patch_truncated, "| files", r.patch_files)
    print(" TRIG:", r.decision_trigger, "| cat", r.failure_category)
    if isinstance(r.conditions_not_yes, str): print(" COND:", s(r.conditions_not_yes, 450))
    if isinstance(r.unmodified_impacts, str): print(" IMPACT:", s(r.unmodified_impacts, 300))
    print(" EXPL:", s(r.explanation, 400))
    pat = rf"{k}\b" if jira else rf"#{k}\b"
    log = subprocess.run(["git", "--git-dir", f"repos/{project}.git", "log", "--all", "-E", f"--grep={pat}", f"--since={t}",
                          "--format=%cI %s"], capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
    seen = set()
    for l in log:
        if s(l[26:], 90) in seen: continue
        seen.add(s(l[26:], 90)); print("  GIT", s(l, 160))
        if len(seen) >= 6: break
    if jira:
        raw = json.load(open(f"data/raw/{project}/{p['issue_id']}.json", encoding="utf-8"))["issue"]
        for l in raw.get("issuelinks") or []:
            print("  LINK", l.get("type"), l.get("outward") or "", l.get("inward") or "")
        from reopen_data.bots import is_bot
        for c in raw["comments"]:
            if c["created"] > t[:19] and not is_bot(c["author"], c["body"]) and not re.search(r"(?i)resolved by pull request|^pushed to|^merged|thanks for", c["body"]):
                print("  COMMENT", c["created"][:10], c["author"], s(c["body"], 250))
