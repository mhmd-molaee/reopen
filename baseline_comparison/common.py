"""Shared by every baseline in this folder: the instance set, the split, and the output files.

Instance set
  The rows of data/features/tagra_<project>.pkl (built by baselines/tagra_features.py, all
  features as of t*). For VS Code, bugs whose linked direct-push commit cannot be the fix are
  dropped, with the same rule as context/build.py `mislinked`, so that the baselines and the
  LLM are evaluated on the same instances.

Split (Methodology 4.7)
  Per project, instances are sorted exactly as context/build.py `load` sorts them, so that the
  baselines and the LLM use the same split: by the t* string of data/processed/<project>.jsonl
  (not converted to UTC; t* is stored with mixed offsets), ties kept in file order. Then cut at
  int(0.6 n) and int(0.8 n): train / val / test. Instances excluded after the split
  (reopen_data.build.POST_SPLIT_EXCLUDE: Spark reverts that failed only outside the patch) count
  in n and in the order, then are dropped, so excluding them moves no other instance.

Groups (team decision, Dec 20 2026)
  `vscode-pr` and `vscode-push` are VS Code's PR fixes and direct pushes (fix_kind pr / commit),
  each trained as its own model. Every function here that takes a project also takes a group. A
  group's split is VS Code's split (cut over all of VS Code), restricted to the group, so the two
  groups' test sets together are VS Code's test set. Jira projects have no direct pushes left
  (reopen_data.build `direct_push`, excluded after the split).

Outputs, all under baseline_comparison/output/
  splits/<project>_split.csv                      key, issue_id, project, fix_kind, t_star_utc,
                                                  label, split
  predictions/<baseline>_<project>_<model>.csv    key, issue_id, project, split, fix_kind,
                                                  y_true, score, threshold, y_pred
  summaries/<baseline>_<project>.json             split sizes, unweighted metrics, settings
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from reopen_data import config
from reopen_data.build import POST_SPLIT_EXCLUDE
from baselines.tagra_features import TEXT, load_features

log = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parent / "output"
SPLITS_DIR = OUT_DIR / "splits"
PRED_DIR = OUT_DIR / "predictions"
SUMMARY_DIR = OUT_DIR / "summaries"

MISLINK_DAYS = 180    # context/build.py `mislinked`
GROUPS = {"vscode-pr": ("vscode", "pr"), "vscode-push": ("vscode", "commit")}   # group -> (project, fix_kind)


def base_project(project: str) -> str:
    """The project a group belongs to (the project itself for a project)."""
    return GROUPS[project][0] if project in GROUPS else project


def _ts(s) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def mislinked_keys(project: str) -> set[str]:
    """VS Code bugs whose linked direct-push commit cannot be the fix: older than the issue,
    or more than 180 days away from its closure. Same rule as context/build.py."""
    out = set()
    with open(config.PROCESSED_DIR / f"{base_project(project)}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("exclude_reason"):
                continue
            p = r["inputs"]["patch"] or {}
            if p.get("kind") != "commit" or not p.get("created_at"):
                continue
            fix, closed = _ts(p["created_at"]), _ts(r["label"].get("closure_time"))
            if fix < _ts(r["inputs"]["created"]) or (closed is not None and abs((fix - closed).days) > MISLINK_DAYS):
                out.add(r["key"])
    return out


def _post_split_excluded(project: str) -> dict[str, tuple[str, int]]:
    """key -> (t* string, line number) of the instances excluded after the split."""
    out = {}
    with open(config.PROCESSED_DIR / f"{base_project(project)}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r.get("exclude_reason") in POST_SPLIT_EXCLUDE:
                out[r["key"]] = (r["t_star"], i)
    return out


def post_split_excluded_labels(project: str) -> dict[str, int]:
    """key -> label (label.reopened) of the instances excluded after the split."""
    out = {}
    with open(config.PROCESSED_DIR / f"{base_project(project)}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("exclude_reason") in POST_SPLIT_EXCLUDE:
                out[r["key"]] = int(r["label"]["reopened"])
    return out


def split_with_post_excluded(project: str, keys) -> dict[str, str]:
    """key -> train / val / test for the usable `keys` and the instances excluded after the
    split, cut at 60/80% of all of them in t* order (the order of load_instances)."""
    order = {**_processed_order(project), **_post_split_excluded(project)}
    every = set(keys) | set(_post_split_excluded(project))
    ranked = sorted((order[k][0], order[k][1], k) for k in every)
    n = len(ranked)
    a, b = int(n * 0.6), int(n * 0.8)
    return {k: "train" if j < a else "val" if j < b else "test" for j, (_, _, k) in enumerate(ranked)}


def _processed_order(project: str) -> dict[str, tuple[str, int]]:
    """key -> (t* string, line number) of the instances used in data/processed/<project>.jsonl."""
    out = {}
    with open(config.PROCESSED_DIR / f"{base_project(project)}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if not r.get("exclude_reason"):
                out[r["key"]] = (r["t_star"], i)
    return out


def load_instances(project: str, keep_mislinked: bool = False, clean=None) -> pd.DataFrame:
    """Feature table of one project, filtered and sorted. `clean`, if given, is applied to
    the text columns into <col>_clean (used by baselines that read the text). For a group
    (GROUPS), the rows of the group, with `_split` set from the whole project's split."""
    group, project = project, base_project(project)
    df = load_features(project)
    if project == "vscode" and not keep_mislinked:
        drop = mislinked_keys(project)
        n0 = len(df)
        df = df[~df["key"].isin(drop)]
        log.info("%s: dropped %d mislinked bugs (%d -> %d)", project, n0 - len(df), n0, len(df))
    order = _processed_order(project)
    missing = set(df["key"]) - set(order)
    if missing:
        raise ValueError(f"{project}: {len(missing)} feature rows not in processed jsonl, e.g. {sorted(missing)[:3]}")
    df = df.assign(t_star_utc=pd.to_datetime(df["t_star"], utc=True),
                   _t_star_str=df["key"].map(lambda k: order[k][0]),
                   _line=df["key"].map(lambda k: order[k][1]))
    df = (df.sort_values(["_t_star_str", "_line"], kind="stable")
            .drop(columns=["_t_star_str", "_line"]).reset_index(drop=True))
    if _post_split_excluded(project):
        parts = split_with_post_excluded(project, df["key"])
        df["_split"] = df["key"].map(parts)
        log.info("%s: %d instances excluded after the split", project, len(parts) - len(df))
    if group in GROUPS:
        if "_split" not in df.columns:
            n = len(df)
            a, b = int(n * 0.6), int(n * 0.8)
            df["_split"] = ["train" if i < a else "val" if i < b else "test" for i in range(n)]
        df = df[df["fix_kind"] == GROUPS[group][1]].reset_index(drop=True)
        log.info("%s: %d instances of %s", group, len(df), project)
    for c in TEXT:
        df[c + "_clean"] = df[c].map(clean) if clean is not None else ""
    return df


def temporal_split(df: pd.DataFrame):
    """60/20/20 by t* (df must already be sorted, as load_instances returns it). If
    load_instances set `_split` (instances excluded after the split), that assignment is used."""
    if "_split" in df.columns:
        return tuple(df[df["_split"] == s].drop(columns="_split").reset_index(drop=True)
                     for s in ("train", "val", "test"))
    n = len(df)
    a, b = int(n * 0.6), int(n * 0.8)
    return tuple(d.reset_index(drop=True) for d in (df.iloc[:a], df.iloc[a:b], df.iloc[b:]))


def split_summary(d: pd.DataFrame) -> dict:
    return {"n": len(d), "positives": int(d["label"].sum()),
            "from": str(d["t_star_utc"].min()) if len(d) else None,
            "to": str(d["t_star_utc"].max()) if len(d) else None}


def export_split(project: str, train, val, test) -> Path:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["key", "issue_id", "project", "fix_kind", "t_star_utc", "label"]
    out = pd.concat([train[cols].assign(split="train"), val[cols].assign(split="val"),
                     test[cols].assign(split="test")], ignore_index=True)
    path = SPLITS_DIR / f"{project}_split.csv"
    out.to_csv(path, index=False)
    return path


def save_predictions(baseline: str, project: str, model: str, parts: dict[str, tuple[pd.DataFrame, np.ndarray]],
                     thr: float) -> Path:
    """parts: split name -> (rows, scores)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, (rows, p) in parts.items():
        frames.append(pd.DataFrame({"key": rows["key"].to_numpy(), "issue_id": rows["issue_id"].to_numpy(),
                                    "project": rows["project"].to_numpy(), "split": split,
                                    "fix_kind": rows["fix_kind"].to_numpy(), "y_true": rows["label"].to_numpy(),
                                    "score": p, "threshold": thr, "y_pred": (p >= thr).astype(int)}))
    path = PRED_DIR / f"{baseline}_{project}_{model}.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def save_summary(baseline: str, project: str, summary: dict) -> Path:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    path = SUMMARY_DIR / f"{baseline}_{project}.json"
    path.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return path