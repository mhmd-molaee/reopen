"""Variant of B3: Kamei et al.'s change metrics and preprocessing, with B1's seven classifiers in
place of Kamei's logistic regression.

Everything but the classifier is as in b3.py:
  train-median filling, Kamei's normalisation, removal of nd and rexp, log(x + 1), random
  undersampling of the train negatives (seed 0), fixed threshold 0.5, same instances and split.

What changes:
  * the classifier: the seven models of baselines/tagra.py (rf, gb, lr, ada, nb, dt, knn) with
    their default hyper-parameters (no tuning, as in Kamei et al.), each behind B1's min-max
    scaler (needed by nb and knn; trees are unaffected) and without SMOTE (undersampling is used);
  * no stepwise selection: it is part of fitting Kamei's logistic regression (AIC comes from its
    likelihood), so every classifier gets all 12 variables left after removing nd and rexp.
    Note for the paper: B3 and this variant therefore differ in two ways at once, the classifier
    and the variable selection; the lr model here (all 12 variables, no selection) helps to
    separate the two.

Outputs (common.py): predictions/<name>_<project>_<model>.csv (val and test),
summaries/<name>_<project>.json (metrics and run times per model).

Usage:
  python -m baseline_comparison.b3_classifier all
  python -m baseline_comparison.b3_classifier hadoop --models rf gb
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from baselines.tagra import make_pipeline, models

from .b3 import FEATURES, REMOVED, SEED, THRESHOLD, check_split, kamei_transform, load, metrics, undersample
from .b3_features import PROJECTS
from .common import save_predictions, save_summary, split_summary, temporal_split

log = logging.getLogger("b3_classifier")


def run(project: str, model_names: list[str], name: str = "b3_classifier", threshold: float = THRESHOLD,
        seed: int = SEED) -> dict:
    df = load(project)
    train, val, test = temporal_split(df)
    check_split(project, train, val, test)

    medians = train[FEATURES].median()
    Xtr, Xva, Xte = (kamei_transform(d[FEATURES], medians) for d in (train, val, test))
    ytr, yva, yte = (d["label"].to_numpy() for d in (train, val, test))
    idx = undersample(ytr, seed)
    Xfit, yfit = Xtr.iloc[idx].to_numpy(dtype=float), ytr[idx]

    summary = {"baseline": name, "project": project, "threshold": threshold, "seed": seed,
               "splits": {"train": split_summary(train), "val": split_summary(val), "test": split_summary(test)},
               "train_after_undersampling": {"n": int(len(idx)), "positives": int(yfit.sum())},
               "removed_kamei": REMOVED, "variables": list(Xtr.columns), "models": {}}
    for m in model_names:
        clf, _ = models()[m]
        t0 = time.perf_counter()
        model = make_pipeline(clf, int(yfit.sum()), smote=False).fit(Xfit, yfit)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pva = model.predict_proba(Xva.to_numpy(dtype=float))[:, 1]
        pte = model.predict_proba(Xte.to_numpy(dtype=float))[:, 1]
        predict_s = time.perf_counter() - t0
        save_predictions(name, project, m, {"val": (val, pva), "test": (test, pte)}, threshold)
        summary["models"][m] = {"metrics": {"val": metrics(yva, pva, threshold), "test": metrics(yte, pte, threshold)},
                                "time_s": {"fit": fit_s, "predict_val_test": predict_s,
                                           "predict_per_instance": predict_s / (len(val) + len(test))}}
        t = summary["models"][m]["metrics"]["test"]
        log.info("%s %-4s test AUC %s  P %.3f  R %.3f  F1 %.3f  FAR %.3f  (fit %.1fs)", project, m,
                 f"{t['auc_roc']:.3f}" if t["auc_roc"] is not None else "n/a",
                 t["precision"], t["recall"], t["f1"], float(t["false_alarm_rate"]), fit_s)
    save_summary(name, project, summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projects", nargs="+", help=f"'all' or any of {PROJECTS}, or a group (vscode-pr, vscode-push)")
    ap.add_argument("--models", nargs="+", default=list(models()), choices=list(models()))
    ap.add_argument("--name", default="b3_classifier", help="prefix of the output files")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the undersampling")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for project in (PROJECTS if args.projects == ["all"] else args.projects):
        run(project, args.models, args.name, args.threshold, args.seed)


if __name__ == "__main__":
    main()
