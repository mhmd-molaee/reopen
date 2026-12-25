"""Label metrics from prediction files, with reweighting for sampled negatives.

  python -m baseline_comparison.metrics                          # every file in output/predictions
  python -m baseline_comparison.metrics b1_*_rf.csv --by fix_kind
  python -m baseline_comparison.metrics b1_spark_rf.csv --keys llm_test_keys.txt
  python -m baseline_comparison.metrics --sample output/llm_sample/llm_test_sample.csv   # the LLM test set

Arguments are prediction files, folders or wildcard patterns (expanded here, so they also work
in Windows cmd); a bare name is looked up in baseline_comparison/output/predictions/.
Files need at least key, project, split, y_true, y_pred (score optional), as written by the
baselines in this folder. LLM prediction files in the same format work too.

Reweighting (Methodology 4.7): Spark kept every reopened issue but only a random 3,000 of the
13,659 never-reopened ones, so each Spark negative stands for 13,659 / 3,000 = 4.553
negatives. Precision, F1, MCC and PR-AUC are computed with that weight; recall, false-alarm
rate and AUC-ROC do not change. A `weight` column in a file overrides this (e.g. for the
1:4 negative sampling of the LLM runs).

`--sample` scores every system on the same instances as the LLM systems: only the keys of an
`llm_sample.py` file, weighted by its `sample_weight` (negative sampling times Spark's 4.553).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from .common import PRED_DIR

SPARK_NEG_WEIGHT = 13_659 / 3_000


def expand(args: list[str]) -> list[Path]:
    out = []
    for a in args or [str(PRED_DIR)]:
        p = Path(a)
        if p.is_dir():
            out += sorted(p.glob("*.csv"))
        elif any(ch in a for ch in "*?["):
            hits = sorted(Path(x) for x in glob.glob(a)) or sorted(PRED_DIR.glob(a))
            out += hits
        elif p.exists():
            out.append(p)
        elif (PRED_DIR / a).exists():
            out.append(PRED_DIR / a)
        else:
            print(f"not found: {a}", file=sys.stderr)
    return out


def weights(df: pd.DataFrame, spark_weight: float) -> np.ndarray:
    if "weight" in df:
        return df["weight"].to_numpy(dtype=float)
    w = np.ones(len(df))
    w[((df["project"] == "spark") & (df["y_true"] == 0)).to_numpy()] = spark_weight
    return w


def label_metrics(y, yhat, w, score=None) -> dict:
    tp = float(w[(y == 1) & (yhat == 1)].sum())
    fp = float(w[(y == 0) & (yhat == 1)].sum())
    fn = float(w[(y == 1) & (yhat == 0)].sum())
    tn = float(w[(y == 0) & (yhat == 0)].sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"n": len(y), "positives": int(y.sum()),
           "precision": prec, "recall": rec,
           "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
           "mcc": matthews_corrcoef(y, yhat, sample_weight=w) if len(set(y)) > 1 else None,
           "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
           "tp": int(((y == 1) & (yhat == 1)).sum()), "fp": int(((y == 0) & (yhat == 1)).sum()),
           "fn": int(((y == 1) & (yhat == 0)).sum()), "tn": int(((y == 0) & (yhat == 0)).sum())}
    if score is not None and 0 < y.sum() < len(y):
        out["auc_roc"] = roc_auc_score(y, score, sample_weight=w)
        out["pr_auc"] = average_precision_score(y, score, sample_weight=w)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="files, folders or patterns (default: output/predictions)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--by", nargs="*", default=[], help="extra grouping columns, e.g. fix_kind")
    ap.add_argument("--spark-weight", type=float, default=SPARK_NEG_WEIGHT)
    ap.add_argument("--keys", help="only these keys (one per line), e.g. the LLM test subset")
    ap.add_argument("--sample", help="an llm_sample.py CSV: only its keys, weighted by its sample_weight")
    ap.add_argument("--out", help="write the table as CSV")
    a = ap.parse_args(argv)
    if a.sample and a.keys:
        ap.error("--sample and --keys exclude each other")

    keys = set(Path(a.keys).read_text().split()) if a.keys else None
    sample = (pd.read_csv(a.sample, dtype={"key": str}).set_index("key")["sample_weight"]
              if a.sample else None)
    rows = []
    for f in expand(a.files):
        df = pd.read_csv(f)
        df = df[df["split"] == a.split]
        if keys is not None:
            df = df[df["key"].astype(str).isin(keys)]
        if sample is not None:
            df = df[df["key"].astype(str).isin(sample.index)]
            df = df.assign(weight=df["key"].astype(str).map(sample).to_numpy())
        if df.empty:
            continue
        df = df.assign(_w=weights(df, a.spark_weight))
        for grp, d in df.groupby(["project"] + a.by):
            grp = grp if isinstance(grp, tuple) else (grp,)
            m = label_metrics(d["y_true"].to_numpy(), d["y_pred"].to_numpy(), d["_w"].to_numpy(),
                              d["score"].to_numpy() if "score" in d and d["score"].notna().all() else None)
            rows.append({"system": f.stem, **dict(zip(["project"] + a.by, grp)), **m})
    if not rows:
        sys.exit("no rows")
    table = pd.DataFrame(rows)
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.3f}".format):
        print(table)
    if a.out:
        table.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
