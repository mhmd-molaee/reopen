"""Turn built contexts into the predictor's input (src/predictor/schemas.py PredictorInput).

    python -m context.export hbase                     data/context/hbase.jsonl -> data/context/predictor/hbase.jsonl
    python -m context.export hbase --contexts data/context/hbase_val.jsonl --sample baseline_comparison/output/llm_sample/llm_val_sample.csv --out hbase_val.jsonl
    python -m context.export spark --contexts data/context/sanity_spark.jsonl --out sanity_spark.jsonl

Evidence ids: R report paragraphs, C comments (and earlier pull requests), H
patch hunks, S retrieved snippets. H and S lines are numbered so the model can
cite ranges. The repository context is its own "## Repository context"
section, last in the material, so diff-only runs can strip it.
"""
from __future__ import annotations

import argparse
import csv
import json
import re

from . import tokens
from .build import OUT_DIR, SOURCE_CUT, _ts, load
from .patch import parse_diff

LANGUAGE = {"spark": "Scala", "hbase": "Java", "hadoop": "Java", "cassandra": "Java", "vscode": "TypeScript"}
MAX_NOT_SHOWN = 15
PR_STATE = {"merged": "merged", "closed": "closed without merge", "open": "still open"}


def _demote(text: str) -> str:
    """Headings in report text must not look like material sections."""
    return re.sub(r"^#{1,2} ", "### ", text, flags=re.M)


def paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks; a fenced code block stays in one piece."""
    out, cur, fenced = [], [], False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            if cur:
                out.append("\n".join(cur))
            cur = []
        else:
            cur.append(line)
    if cur:
        out.append("\n".join(cur))
    return [p.strip() for p in out if p.strip()]


def hunks(diff: str) -> tuple[list[tuple[str, int, list[str]]], bool]:
    """(path, first line number, numbered lines) per hunk, and whether a hunk was cut."""
    out, cut = [], bool(tokens.CUT_LINE.search(diff))
    for f in parse_diff(diff):
        path = f.new_path or f.old_path
        for h in f.hunks:
            lines = [l for l in h["lines"] if not l.startswith("\\")]
            if lines:
                out.append((path, max(h["new"], 1), lines))
    return out, cut


def metadata(ctx: dict) -> str:
    """Short key-value header of the report (paper Section 4.2.2)."""
    bug = ctx["bug"]
    fields = [("Type", bug.get("type")), ("Priority", bug.get("priority"))]
    fields += [(name, ", ".join(bug.get(k) or [])) for name, k in
               (("Labels", "labels"), ("Components", "components"), ("Affects versions", "affects_versions"))]
    if bug.get("created") and ctx.get("t_star"):
        days = (_ts(ctx["t_star"]) - _ts(bug["created"])).total_seconds() / 86400
        fields.append(("Fix landed", f"{max(days, 0):.1f} days after the report"))
    return "\n".join(f"{k}: {v}" for k, v in fields if v)


def material(ctx: dict) -> tuple[str, dict, bool]:
    evidence, parts = {}, []

    bug = ctx["bug"]
    report = [bug["summary"]] + paragraphs(_demote(bug["description"] or ""))
    lines = [x for x in ("## Bug report", metadata(ctx)) if x]
    for i, p in enumerate(report, 1):
        lines.append(f"[R{i}] {p}")
        evidence[f"R{i}"] = None
    parts.append("\n\n".join(lines))

    lines, n = ["## Comments before t*"], 0
    for c in ctx["comments"]:
        if not c["author"]:  # "[k more comments omitted]"
            lines.append(c["body"])
            continue
        n += 1
        lines.append(f"[C{n}] {c['author']} ({(c['created'] or '')[:10]}): {_demote(c['body'])}")
        evidence[f"C{n}"] = None
    review = ctx.get("review") or []
    if review:
        lines.append("Review of the pull request, before the merge:")
    for c in review:
        if not c["author"]:  # "[k more review comments omitted]"
            lines.append(c["body"])
            continue
        n += 1
        where = f"{c['kind']}" + (f" on {c['where']}" if c.get("where") else "")
        text = f": {_demote(c['body'])}" if c["body"] else ""
        lines.append(f"[C{n}] {c['author']} ({(c['created'] or '')[:10]}, {where}){text}")
        evidence[f"C{n}"] = None
    for pr in ctx["prior_prs"]:
        n += 1
        lines.append(f"[C{n}] Earlier pull request, {PR_STATE.get(pr.get('state'), pr.get('state'))} by t*: "
                     f"{pr.get('title') or ''}".rstrip())
        evidence[f"C{n}"] = None
    if n == 0:
        lines.append("None.")
    parts.append("\n\n".join(lines))

    patch = ctx["patch"]
    hs, cut = hunks(patch["diff"])
    lines = ["## Patch", f"{'Pull request' if patch['kind'] == 'pr' else 'Commit'}: {patch['title']}"]
    if patch.get("body"):
        lines.append(_demote(patch["body"]))
    for i, (path, start, body) in enumerate(hs, 1):
        end = start + len(body) - 1
        lines.append(f"[H{i}:{start}-{end}] {path}\n" + tokens.numbered("\n".join(body), start, ":"))
        evidence[f"H{i}"] = [start, end]
    if patch["summarized"]:
        notes = [f"- {s}" for s in patch["summarized"][:MAX_NOT_SHOWN]]
        if len(patch["summarized"]) > MAX_NOT_SHOWN:
            notes.append(f"- and {len(patch['summarized']) - MAX_NOT_SHOWN} more files")
        lines.append("Not shown:\n" + "\n".join(notes))
    if not hs and not patch["summarized"]:
        lines.append("The diff of this patch is not available.")
    if ctx["delta"]:
        changed = ", ".join(f"{d['symbol']} ({'/'.join(d['change'])})" for d in ctx["delta"][:40])
        more = f", and {len(ctx['delta']) - 40} more" if len(ctx["delta"]) > 40 else ""
        lines.append(f"Changed symbols: {changed}{more}")
    parts.append("\n\n".join(lines))

    lines = ["## Repository context",
             "Unmodified code at the commit the patch was written against. None of it is in the diff."]
    for i, r in enumerate(ctx["retrieved"], 1):
        start, end = r["lines"]
        body = r["text"].split("\n")[:end - start + 1]
        end = start + len(body) - 1
        lines.append(f"[S{i}:{start}-{end}] {r['path']} ({r['why']})\n" + tokens.numbered("\n".join(body), start))
        evidence[f"S{i}"] = [start, end]
    if len(lines) == 2:
        lines.append("None retrieved.")
    parts.append("\n\n".join(lines))

    truncated = cut or any(": diff omitted for space, " in s or s == SOURCE_CUT for s in patch["summarized"])
    return "\n\n".join(parts) + "\n", evidence, truncated


def export_one(ctx: dict, record: dict, weight: float = 1.0) -> dict:
    text, evidence, truncated = material(ctx)
    project = ctx["project"]
    return {
        "instance_id": f"{project}-{ctx['key'].lstrip('#')}",
        "project": project,
        "language": LANGUAGE[project],
        "mode": "rag",
        "fix_type": "pr" if ctx["patch"]["kind"] == "pr" else "direct_push",
        "ground_truth": int(bool(record["label"]["reopened"])),
        "sample_weight": weight,
        "is_patch_truncated": truncated,
        "user_prompt": text,
        "valid_evidence": evidence,
    }


def read_sample(path, project: str) -> dict[str, float]:
    """key -> sample_weight, from the CSV that baseline_comparison.llm_sample writes."""
    with open(path, encoding="utf-8", newline="") as f:
        return {r["key"]: float(r["sample_weight"]) for r in csv.DictReader(f) if r["project"] == project}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--contexts", help="default data/context/<project>.jsonl")
    ap.add_argument("--out", help="file name under data/context/predictor/")
    ap.add_argument("--sample", help="CSV from baseline_comparison.llm_sample: only these bugs, with their weights")
    a = ap.parse_args()
    weights = read_sample(a.sample, a.project) if a.sample else None
    records = {r["key"]: r for r in load(a.project) if not r.get("exclude_reason")}
    src = a.contexts or OUT_DIR / f"{a.project}.jsonl"
    out = OUT_DIR / "predictor" / (a.out or f"{a.project}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for line in f:
            ctx = json.loads(line)
            if weights is not None and ctx["key"] not in weights:
                continue
            weight = weights.pop(ctx["key"]) if weights is not None else 1.0
            g.write(json.dumps(export_one(ctx, records[ctx["key"]], weight)) + "\n")
            n += 1
    print(f"{n} instances -> {out}")
    if weights:
        print(f"WARNING: {len(weights)} sampled bugs have no context yet: {', '.join(sorted(weights)[:5])} ...")


if __name__ == "__main__":
    main()
