"""Baseline B3: just-in-time defect prediction of Kamei et al. (TSE 2013) on the submitted patch.

Features: baseline_comparison/output/features/b3_<project>.csv, written by b3_features.py.
Instances and split: common.py, the same as B1 and B2 (checked against output/splits/).

Model, following Kamei et al.:
  1. Missing values (see b3_features.py) are filled with the train median.
  2. Normalisation: la and ld divided by lt; lt and nuc divided by nf. A change that only adds
     new files has lt = 0, so the denominators are max(lt, 1) and max(nf, 1).
  3. nd (correlated with nf) and rexp (correlated with exp) are removed.
  4. log(x + 1) of every metric except the Boolean fix.
  5. The train negatives are randomly undersampled to the number of train positives (seed 0).
     Validation and test are not resampled.
  6. Logistic regression (no penalty). Variables are chosen by stepwise selection (both
     directions, starting from all variables) on AIC. Kamei et al. use Mallows' Cp, which is the
     linear-regression form of the same criterion. A variable that is constant in the training
     data is dropped first.
  7. Fixed threshold 0.5 (Kamei et al.), not tuned on validation.

Outputs (common.py): predictions/<name>_<project>_lr.csv (val and test), summaries/<name>_<project>.json
(selected variables, coefficients and odds ratios, metrics, run times).

Usage:
  python -m baseline_comparison.b3 all
  python -m baseline_comparison.b3 hadoop --threshold 0.5 --seed 0 --name b3
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from baselines.tagra import label_metrics

from .b3_features import FEAT_DIR, PROJECTS
from .common import SPLITS_DIR, base_project, load_instances, save_predictions, save_summary, split_summary, temporal_split

log = logging.getLogger("b3")

FEATURES = ["ns", "nd", "nf", "entropy", "la", "ld", "lt", "fix", "ndev", "age", "nuc", "exp", "rexp", "sexp"]
REMOVED = ["nd", "rexp"]          # Kamei et al.: correlated with nf and exp
THRESHOLD = 0.5
SEED = 0


# ======================================================================= data
def load(project: str) -> pd.DataFrame:
    """common.py's instances (same rows and order as B1/B2) with the B3 features joined by key."""
    df = load_instances(project)
    feats = pd.read_csv(FEAT_DIR / f"b3_{base_project(project)}.csv", dtype={"key": str})
    missing = set(df["key"]) - set(feats["key"])
    if missing:
        raise ValueError(f"{project}: {len(missing)} instances have no B3 features, e.g. {sorted(missing)[:3]}")
    keep = [c for c in df.columns if c not in FEATURES]
    return df[keep].merge(feats[["key", *FEATURES, "size_source"]], on="key", how="left", validate="one_to_one")


def check_split(project: str, train, val, test) -> None:
    """The split must be the one B1 and B2 used (output/splits/<project>_split.csv)."""
    path = SPLITS_DIR / f"{project}_split.csv"
    if not path.exists():
        log.warning("%s: %s not found, split not checked", project, path.name)
        return
    ref = pd.read_csv(path, dtype={"key": str})
    ours = [(str(k), s) for d, s in ((train, "train"), (val, "val"), (test, "test")) for k in d["key"]]
    theirs = list(zip(ref["key"].astype(str), ref["split"].astype(str)))
    if ours != theirs:
        diff = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
        raise ValueError(f"{project}: split differs from {path.name}: {len(ours)} vs {len(theirs)} rows, "
                         f"{len(diff)} positions differ, first: {[(ours[i], theirs[i]) for i in diff[:3]]}")
    log.info("%s: split identical to %s", project, path.name)


def kamei_transform(X: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    X = X.fillna(medians)
    lt, nf = X["lt"].clip(lower=1), X["nf"].clip(lower=1)
    out = X.assign(la=X["la"] / lt, ld=X["ld"] / lt, lt=X["lt"] / nf, nuc=X["nuc"] / nf).drop(columns=REMOVED)
    for c in out.columns:
        if c != "fix":
            out[c] = np.log1p(out[c])
    return out


def undersample(y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.sort(np.concatenate([pos, rng.choice(neg, size=min(len(pos), len(neg)), replace=False)]))


# ======================================================================= model
def fit_logit(X: pd.DataFrame, y: np.ndarray):
    m = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=10_000).fit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    loglik = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return m, 2 * (X.shape[1] + 1) - 2 * loglik


def stepwise(X: pd.DataFrame, y: np.ndarray):
    """Stepwise selection on AIC, both directions, starting from all non-constant variables."""
    constant = [c for c in X.columns if X[c].nunique() <= 1]
    pool = [c for c in X.columns if c not in constant]
    cols = list(pool)
    _, best = fit_logit(X[cols], y)
    while True:
        moves = [(fit_logit(X[[c for c in cols if c != r]], y)[1], "drop", r) for r in cols if len(cols) > 1]
        moves += [(fit_logit(X[cols + [a]], y)[1], "add", a) for a in pool if a not in cols]
        if not moves:
            break
        aic, how, var = min(moves)
        if aic >= best - 1e-9:
            break
        cols = [c for c in cols if c != var] if how == "drop" else cols + [var]
        best = aic
    cols = [c for c in pool if c in cols]          # keep the original order
    model, aic = fit_logit(X[cols], y)
    return model, cols, aic, constant


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    out = dict(label_metrics(y, p, thr))
    two = len(np.unique(y)) == 2
    out["auc_roc"] = float(roc_auc_score(y, p)) if two else None
    out["pr_auc"] = float(average_precision_score(y, p)) if two else None
    return out


# ======================================================================= run
def run(project: str, name: str = "b3", threshold: float = THRESHOLD, seed: int = SEED) -> dict:
    df = load(project)
    train, val, test = temporal_split(df)
    check_split(project, train, val, test)

    medians = train[FEATURES].median()
    Xtr, Xva, Xte = (kamei_transform(d[FEATURES], medians) for d in (train, val, test))
    ytr = train["label"].to_numpy()

    t0 = time.perf_counter()
    idx = undersample(ytr, seed)
    model, cols, aic, constant = stepwise(Xtr.iloc[idx].reset_index(drop=True), ytr[idx])
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pva = model.predict_proba(Xva[cols])[:, 1]
    pte = model.predict_proba(Xte[cols])[:, 1]
    predict_s = time.perf_counter() - t0

    save_predictions(name, project, "lr", {"val": (val, pva), "test": (test, pte)}, threshold)
    coef = dict(zip(cols, model.coef_[0].tolist()))
    summary = {
        "baseline": name, "project": project, "model": "lr", "threshold": threshold, "seed": seed,
        "splits": {"train": split_summary(train), "val": split_summary(val), "test": split_summary(test)},
        "train_after_undersampling": {"n": int(len(idx)), "positives": int(ytr[idx].sum())},
        "removed_kamei": REMOVED, "dropped_constant": constant, "selected": cols, "aic": aic,
        "intercept": float(model.intercept_[0]), "coefficients": coef,
        "odds_ratios": {k: float(np.exp(v)) for k, v in coef.items()},
        "train_medians_used_for_missing": {k: (None if pd.isna(v) else float(v)) for k, v in medians.items()},
        "missing_values": {k: int(v) for k, v in df[FEATURES].isna().sum().items() if v},
        "size_source": dict(Counter(df["size_source"])),
        "metrics": {"val": metrics(val["label"].to_numpy(), pva, threshold),
                    "test": metrics(test["label"].to_numpy(), pte, threshold)},
        "time_s": {"fit_incl_selection": fit_s, "predict_val_test": predict_s,
                   "predict_per_instance": predict_s / (len(val) + len(test))},
    }
    save_summary(name, project, summary)
    m = summary["metrics"]["test"]
    log.info("%s: selected %s | test %s | fit %.1fs", project, cols,
             {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, fit_s)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("projects", nargs="+", help=f"'all' or any of {PROJECTS}, or a group (vscode-pr, vscode-push)")
    ap.add_argument("--name", default="b3", help="prefix of the output files")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the undersampling")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for project in (PROJECTS if args.projects == ["all"] else args.projects):
        run(project, args.name, args.threshold, args.seed)


if __name__ == "__main__":
    main()