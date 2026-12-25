"""Instances for the LLM systems (ours, B4, B5) and their weights (Methodology 4.7).

Per project, from output/splits/<project>_split.csv (the split shared by every system): all
positives of the split, plus negatives sampled at a ratio of 1:4 (seed 0, without replacement;
all negatives if there are fewer). Instances excluded after the split (Spark reverts that failed
only outside the patch, Jira direct pushes; common.py) are drawn as if they were still there,
in their t* place, then dropped, so the sample is the one drawn before they were excluded, minus
them. The baselines are evaluated on the full split as well.
Develop the prompt on --split val; the test sample is for the final run only.

Weights, so that precision, F1, MCC and the false-alarm rate refer to the natural prevalence:
  sampling_weight  positives 1; negatives (all negatives) / (sampled negatives), the inverse
                   sampling rate of Methodology 4.7
  spark_weight     Spark negatives 13,659 / 3,000 = 4.553 (Spark's never-reopened issues were
                   capped at a random 3,000 when the dataset was built); 1 elsewhere
  sample_weight    the product. This is the value for PredictorInput.sample_weight; set on
                   every row, Amir's evaluation then applies no further Spark correction.

Outputs, under baseline_comparison/output/llm_sample/:
  <project>_keys.txt      one issue key per line, for `python -m context.build <project> --split test --keys ...`
  llm_test_sample.csv     key, project, fix_kind, label, sampling_weight, spark_weight, sample_weight;
                          the file for `python -m context.export <project> --sample ...`
  <project>_val_keys.txt, llm_val_sample.csv    the same for --split val

Usage:
  python -m baseline_comparison.llm_sample
  python -m baseline_comparison.llm_sample --split val
  python -m baseline_comparison.llm_sample --ratio 4 --seed 0
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import common
from .common import OUT_DIR, SPLITS_DIR

PROJECTS = ["spark", "hbase", "hadoop", "cassandra", "vscode"]
SPARK_NEG_WEIGHT = 13_659 / 3_000          # same as metrics.py (4.553)
SAMPLE_DIR = OUT_DIR / "llm_sample"


def sample_project(project: str, ratio: int, seed: int, part: str = "test") -> pd.DataFrame:
    split = pd.read_csv(SPLITS_DIR / f"{project}_split.csv", dtype={"key": str})
    rows = split[split["split"] == part].reset_index(drop=True)
    pos = rows[rows["label"] == 1]
    neg = rows[rows["label"] == 0]
    # Instances excluded after the split (common.POST_SPLIT_EXCLUDE) are drawn as if they were
    # still there, in their t* place, then dropped: the rest of the sample stays as it was drawn.
    gone = common.post_split_excluded_labels(project)
    if gone:
        parts = common.split_with_post_excluded(project, split["key"])
        order = {**common._processed_order(project), **common._post_split_excluded(project)}
        gone = {k: y for k, y in gone.items() if parts.get(k) == part}
        every = sorted(list(rows["key"]) + list(gone), key=lambda k: order[k])
        label = {**dict(zip(rows["key"], rows["label"])), **gone}
        neg_all = [k for k in every if label[k] == 0]
        n_pos = sum(label[k] for k in every)
    else:
        neg_all, n_pos = list(neg["key"]), len(pos)
    n = min(ratio * n_pos, len(neg_all))
    rng = np.random.default_rng(seed)
    drawn = {neg_all[i] for i in rng.choice(len(neg_all), size=n, replace=False)}
    picked = neg[neg["key"].isin(drawn)]
    n = len(picked)
    out = pd.concat([pos, picked]).sort_index()      # keep the split's (t*) order
    out = out[["key", "project", "fix_kind", "label"]].reset_index(drop=True)
    neg_w = len(neg) / n if n else 1.0
    out["sampling_weight"] = np.where(out["label"] == 1, 1.0, neg_w)
    out["spark_weight"] = np.where((out["label"] == 0) & (project == "spark"), SPARK_NEG_WEIGHT, 1.0)
    out["sample_weight"] = out["sampling_weight"] * out["spark_weight"]
    print(f"{project:10} {part} {len(rows):5} ({len(pos)} pos / {len(neg)} neg) -> sample {len(out):5} "
          f"({len(pos)} pos / {n} neg) | negative sampling weight {neg_w:.3f}"
          + (f" x Spark {SPARK_NEG_WEIGHT:.3f}" if project == "spark" else ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ratio", type=int, default=4, help="negatives per positive")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split == "test" else f"_{args.split}"
    frames = []
    for project in PROJECTS:
        df = sample_project(project, args.ratio, args.seed, args.split)
        (SAMPLE_DIR / f"{project}{suffix}_keys.txt").write_text("\n".join(df["key"]) + "\n", encoding="utf-8")
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True)
    allp.to_csv(SAMPLE_DIR / f"llm_{args.split}_sample.csv", index=False)
    print(f"total {len(allp)} instances ({int(allp['label'].sum())} positives) -> {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
