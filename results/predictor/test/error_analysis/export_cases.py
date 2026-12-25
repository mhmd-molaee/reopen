"""Export our system's (rag, GPT Luna, 9k patch budget) test-sample cases per project into
true-positive, false-positive and false-negative CSVs, for error analysis.

The instances, labels and predictions are exactly those scored in metrics_test_groups.csv
(data/context/resume/groups_test.py): the LLM test sample (Jira direct pushes excluded, VS Code PR fixes
and direct pushes both kept, with a fix_kind column) and InstanceResult.decision.

usage (repo root): python results/predictor/test/error_analysis/export_cases.py
writes results/predictor/test/error_analysis/<project>_{tp,fp,fn}.csv

The analysis columns at the end (failure_source, evidence, notes) come from the hand-written
annotations/<project>.csv (key, failure_source, evidence, notes), so re-running keeps them.
failure_source values:
  label                  the label is wrong or doubtful (FN: the reopen does not show a faulty patch;
                         FP: the patch did fall short, but no reopen or link records it)
  model_reasoning        what was needed was in the prompt; the model misjudged it
  retrieval              the code that shows the problem was not in the retrieved context
  other:decision_rule    the model's own findings were right, the reporting rule (decision) flipped them
  other:patch_truncated  the flag rests on an "unclear" condition that is unclear only because the patch
                         was cut to the 9k budget (or a lock file was left out of the prompt)
  other:out_of_scope     the failure cannot be seen in code at the base revision (runtime, flakiness,
                         CI or environment, other versions or branches, external users, project policy)
  other:wrong_patch      the instance's patch is not the fix that landed (VS Code: a PR-branch commit
                         from the issue timeline, squashed away, while the PR landed in another form)
VS Code is annotated for a random sample only (annotations/vscode_sample.csv: 40 FP, 40 FN).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = ["src"]
from evaluation.metrics import load_results  # noqa: E402

PROJECTS = ["spark", "hbase", "hadoop", "cassandra", "vscode"]
OUT = Path("results/predictor/test/error_analysis")
norm = lambda k: str(k).lstrip("#")
sample = pd.read_csv("baseline_comparison/output/llm_sample/llm_test_sample.csv", dtype={"key": str})
sample["k"] = sample.key.map(norm)


def processed(project):
    d = {}
    for line in open(f"data/processed/{project}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        d[norm(r["key"])] = r
    return d


SNIPPET = re.compile(r"^\[S\d+(?::[\d-]+)?\] (\S+)", re.M)


def contexts(project):
    """Context records by key. data/context/<project>_test.jsonl is incomplete for VS Code (one
    record), so for a missing key the retrieved paths are read from the prompt the predictor was
    given (data/context/predictor/<project>_test.jsonl, '[S#:lines] path' headers)."""
    d = {}
    for line in open(f"data/context/{project}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        d[norm(r["key"])] = r
    for line in open(f"data/context/predictor/{project}_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        k = r["instance_id"].split("-", 1)[1]
        if k not in d:
            u = r["user_prompt"]
            d[k] = {"retrieved": [{"path": m} for m in SNIPPET.findall(u)]}
    return d


def trigger(x):
    """Why the decision rule said reopen (or the strongest thing that did not count)."""
    v = x.verdict
    parts = []
    if x.gap_ids:
        parts.append("gap:" + ",".join(x.gap_ids))
    if x.break_ids:
        parts.append("break:" + ",".join(x.break_ids))
    if v is not None:
        unclear = [c.id for c in v.conditions if c.addressed == "unclear"
                   and any(s.strip("[]").upper().startswith("R") for s in c.source)]
        if unclear:
            parts.append("unclear_report_condition:" + ",".join(unclear)
                         + ("" if v.missing_evidence_kind != "runtime" else " (runtime: not counted)"))
    if x.defect_ids:
        parts.append("defect_only(not counted alone):" + ",".join(x.defect_ids))
    if x.unverified:
        parts.append("unverified(dropped):" + ",".join(x.unverified))
    return "; ".join(parts)


def clip(s, n=1500):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + " ..."


def row(project, x, s, p, c):
    lab, inp = p["label"], p.get("inputs") or {}
    patch = inp.get("patch") or {}
    v = x.verdict
    reopens = lab.get("reopens") or []
    reopen_txt = " || ".join(
        f"{r.get('time', '')[:10]} by {r.get('author', '')}: "
        + clip(" | ".join(cc.get("body", "") for cc in (r.get("context") or [])[:3]), 400)
        for r in reopens)
    caused = "; ".join(f"{cl['key']} ({cl['link']}, filed {cl['created'][:10]})" for cl in lab.get("caused_later") or [])
    retrieved = (c or {}).get("retrieved") or []
    return {
        "key": s.key,
        "url": p.get("url", ""),
        "fix_kind": s.fix_kind,
        "pr_or_commit_url": patch.get("url", ""),
        "landed_as": patch.get("landed_as", ""),
        "t_star": p.get("t_star", ""),
        "sample_weight": s.sample_weight,
        "ground_truth": int(s.label),
        "predicted": x.decision,
        "summary": clip((c or {}).get("bug", {}).get("summary", "")),
        "bug_type": (c or {}).get("bug", {}).get("type", ""),
        "label_reopened_status": lab.get("reopened_status"),
        "label_n_reopens_after_fix": lab.get("n_reopens_after_fix"),
        "label_reopens": reopen_txt,
        "label_caused_later": caused,
        "patch_files": len(patch.get("files") or []),
        "patch_truncated": x.is_patch_truncated,
        "n_retrieved": len(retrieved),
        "retrieved_paths": "; ".join(r.get("path", "") for r in retrieved[:12]),
        "n_comments_before_t_star": len((c or {}).get("comments") or []),
        "n_review_items": len((c or {}).get("review") or []),
        "decision_trigger": trigger(x),
        "model_prediction": v.prediction if v else "",
        "failure_category": x.failure_category,
        "evidence_status": x.evidence_status,
        "missing_evidence_kind": v.missing_evidence_kind if v else "",
        "missing_evidence": clip(v.missing_evidence if v else ""),
        "conditions_not_yes": clip(" || ".join(
            f"{cd.id}[{cd.addressed}; src {','.join(cd.source)}]: {cd.condition}"
            + (f" -- unhandled: {cd.unhandled_part}" if cd.unhandled_part else "")
            for cd in (v.conditions if v else []) if cd.addressed != "yes"), 2500),
        "unmodified_impacts": clip(" || ".join(
            f"{u.snippet} via {u.changed_by}: {u.problem}" for u in (v.unmodified_impacts if v else [])), 2000),
        "patch_defects": clip(" || ".join(f"{d.hunk}: {d.defect} -> {d.failure}"
                                          for d in (v.patch_defects if v else [])), 2000),
        "explanation": clip(v.explanation if v else "", 3000),
        "recommended_fix": clip(v.recommended_fix if v else "", 1500),
        "n_hallucinated_citations": x.n_hallucinated,
        # manual analysis
        "failure_source": "",
        "evidence": "",
        "notes": "",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for project in PROJECTS:
        res = {norm(x.instance_id.split("-", 1)[1]): x
               for x in load_results(f"results/predictor/test/{project}_test_rag_luna.jsonl") if x.error is None}
        proc, ctx = processed(project), contexts(project)
        buckets = {"tp": [], "fp": [], "fn": []}
        for s in sample[sample.project == project].itertuples():
            x = res[s.k]
            pred, y = x.decision == "reopen", bool(s.label)
            b = "tp" if pred and y else "fp" if pred else "fn" if y else None
            if b:
                buckets[b].append(row(project, x, s, proc[s.k], ctx.get(s.k)))
        notes = OUT / "annotations" / f"{project}.csv"
        ann = (pd.read_csv(notes, dtype=str, keep_default_na=False).set_index("key")
               if notes.exists() else pd.DataFrame(columns=["failure_source", "evidence", "notes"]))
        for b, rows in buckets.items():
            df = pd.DataFrame(rows)
            for col in ("failure_source", "evidence", "notes"):
                if len(df):
                    df[col] = df.key.map(ann[col]).astype(object).fillna("") if col in ann else ""
            df.to_csv(OUT / f"{project}_{b}.csv", index=False, encoding="utf-8-sig")
        print(project, {b: len(r) for b, r in buckets.items()})


if __name__ == "__main__":
    main()
