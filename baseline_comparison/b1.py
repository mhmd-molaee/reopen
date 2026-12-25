"""B1 (Methodology 4.6): Tagra et al.-style classifier, re-run on the final split.

  python -m baseline_comparison.b1 all --with-text --name b1     # B1
  python -m baseline_comparison.b1 all --name b1_no_text         # ablation "B1 without text"
  python -m baseline_comparison.b1 hadoop --with-text --keep-mislinked   # = Nov 23 run

This reuses Mohammad's implementation in baselines/tagra.py unchanged (classifiers and their
search spaces, SMOTE, tuning, threshold choice, text cleaning) and adds:
  * B1 includes Tagra's description and comment text features, one TF-IDF + Naive Bayes
    probability each (--with-text); without --with-text the same pipeline runs on the
    metadata only, which is reported as the ablation "B1 without text" (from discussions
    with Mohammad);
  * the shared instance set and split of baseline_comparison/common.py;
  * one prediction file per model (val + test) for metrics.py, the LLM comparison and
    McNemar's test.

Metrics printed here are unweighted; Spark needs reweighting (baseline_comparison/metrics.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder
from imblearn.pipeline import Pipeline

from reopen_data import config
from baselines.tagra import (AutoSpearman, MIN_CATEGORY_FREQ, SEED, best_threshold, clean_text, fit_model,
                             label_metrics, make_pipeline, models)
from baselines.tagra_features import CATEGORICAL, CYCLIC, MULTI, NUMERIC, TEXT

from . import common

log = logging.getLogger(__name__)
NAME = "b1"


class Preprocessor:
    """Steps 1-2 of the Tagra pipeline (as in baselines/tagra.py TagraPreprocessor), with the
    text probabilities optional."""

    def __init__(self, use_text: bool = False, text_folds: int = 5):
        self.use_text, self.text_folds = use_text, text_folds
        self.categorical = list(CATEGORICAL)

    def fit_transform(self, X: pd.DataFrame, y) -> np.ndarray:
        y = np.asarray(y)
        num = X[NUMERIC].astype(float)
        self.medians_ = num.median()
        num = num.fillna(self.medians_).fillna(0)
        self.autospearman_ = AutoSpearman().fit(num)
        self.onehot_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQ,
                                     sparse_output=False).fit(X[self.categorical].astype(str))
        self.multi_ = {}
        for c in MULTI:
            v = CountVectorizer(tokenizer=lambda s: [t for t in s.split("|") if t], token_pattern=None,
                                lowercase=False, binary=True, min_df=MIN_CATEGORY_FREQ)
            try:
                v.fit(X[c].fillna(""))
            except ValueError:
                v = None
            self.multi_[c] = v
        self.text_, oof = {}, {}
        if self.use_text:
            n_pos = int(y.sum())
            folds = min(self.text_folds, n_pos, len(y) - n_pos)
            for c in TEXT:
                pipe = Pipeline([("tfidf", TfidfVectorizer(min_df=2, max_features=50_000)), ("nb", MultinomialNB())])
                docs = X[c + "_clean"].fillna("")
                if folds >= 2:
                    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
                    oof[c] = cross_val_predict(pipe, docs, y, cv=cv, method="predict_proba")[:, 1]
                else:
                    oof[c] = np.full(len(y), y.mean())
                self.text_[c] = pipe.fit(docs, y)
        out = self._assemble(X, num, oof)
        self.feature_names_ = out.columns.tolist()
        return out.to_numpy(dtype=float)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num = X[NUMERIC].astype(float).fillna(self.medians_).fillna(0)
        text = {c: m.predict_proba(X[c + "_clean"].fillna(""))[:, 1] for c, m in self.text_.items()}
        return self._assemble(X, num, text).to_numpy(dtype=float)

    def _assemble(self, X, num, text) -> pd.DataFrame:
        parts = [self.autospearman_.transform(num).reset_index(drop=True),
                 X[CYCLIC].astype(float).reset_index(drop=True),
                 pd.DataFrame(self.onehot_.transform(X[self.categorical].astype(str)),
                              columns=self.onehot_.get_feature_names_out(self.categorical))]
        for c, v in self.multi_.items():
            if v is not None:
                parts.append(pd.DataFrame(v.transform(X[c].fillna("")).toarray(),
                                          columns=[f"{c}={t}" for t in v.get_feature_names_out()]))
        if text:
            parts.append(pd.DataFrame({f"{c}_nb_prob": text[c] for c in text}))
        return pd.concat(parts, axis=1)

    def groups(self) -> dict[str, list[str]]:
        g = {c: [c] for c in self.autospearman_.selected_}
        g["weekday"] = list(CYCLIC)
        g.update({c: [c] for c in self.categorical + list(MULTI)})
        g.update({c: [c + "_clean"] for c in self.text_})
        return g


def permutation_importance(model, prep: Preprocessor, X: pd.DataFrame, y, repeats=10) -> list[dict]:
    """AUC drop when one raw feature is shuffled (as in baselines/tagra.py)."""
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, model.predict_proba(prep.transform(X))[:, 1])
    out = []
    for name, cols in prep.groups().items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for c in cols:
                Xp[c] = Xp[c].to_numpy()[perm]
            drops.append(base - roc_auc_score(y, model.predict_proba(prep.transform(Xp))[:, 1]))
        out.append({"feature": name, "auc_drop_mean": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return sorted(out, key=lambda r: -r["auc_drop_mean"])


def run(project: str, model_names: list[str], tune: bool, n_iter: int, threshold_metric: str, importance: bool,
        use_text: bool, keep_mislinked: bool, baseline: str) -> dict:
    df = common.load_instances(project, keep_mislinked, clean_text if use_text else None)
    train, val, test = common.temporal_split(df)
    if not keep_mislinked:  # the official split is the one on the shared instance set
        common.export_split(project, train, val, test)
    split = {"train": common.split_summary(train), "val": common.split_summary(val),
             "test": common.split_summary(test)}
    log.info("%s split: %s", project, json.dumps(split))

    ytr, yva, yte = (d["label"].to_numpy() for d in (train, val, test))
    prep = Preprocessor(use_text=use_text)
    Xtr = prep.fit_transform(train, ytr)
    Xva, Xte = prep.transform(val), prep.transform(test)
    res = {"baseline": baseline, "project": project, "use_text": use_text, "keep_mislinked": keep_mislinked,
           "tuned": tune, "split": split,
           "autospearman": {"selected": prep.autospearman_.selected_, "dropped": prep.autospearman_.dropped_},
           "n_encoded_features": len(prep.feature_names_), "models": {}}
    for m in model_names:
        t0 = time.time()
        model, params = fit_model(m, Xtr, ytr, tune, n_iter)
        pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
        thr = best_threshold(yva, pva, threshold_metric)
        common.save_predictions(baseline, project, m, {"val": (val, pva), "test": (test, pte)}, thr)
        res["models"][m] = {"params": params,
                            "val_auc": roc_auc_score(yva, pva) if 0 < yva.sum() < len(yva) else None,
                            "test_unweighted": label_metrics(yte, pte, thr), "seconds": round(time.time() - t0, 1)}
        log.info("%s %s: %s", project, m, json.dumps(res["models"][m]["test_unweighted"], default=float))
    best = max(res["models"], key=lambda m: res["models"][m]["val_auc"] or 0)
    res["best_model_by_val_auc"] = best
    if importance and 0 < yte.sum() < len(yte):
        clf, _ = models()[best]
        clf.set_params(**res["models"][best]["params"])
        plain = make_pipeline(clf, int(ytr.sum()), smote=False).fit(Xtr, ytr)
        res["permutation_importance"] = {"model": best, "data": "test",
                                         "ranking": permutation_importance(plain, prep, test, yte)}
    common.save_summary(baseline, project, res)
    return res


def show(r: dict):
    s = r["split"]
    print(f"\n== {r['baseline']} {r['project']}  text={r['use_text']}  "
          f"train {s['train']['n']}/{s['train']['positives']}+  "
          f"val {s['val']['n']}/{s['val']['positives']}+  test {s['test']['n']}/{s['test']['positives']}+")
    print(f"{'model':5s} {'valAUC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'MCC':>6s} {'FAR':>6s} {'AUC':>6s}")
    f = lambda x: f"{x:6.3f}" if x is not None else "   n/a"
    for m, v in r["models"].items():
        t = v["test_unweighted"]
        print(f"{m:5s} {f(v['val_auc']):>7s} {f(t['precision'])} {f(t['recall'])} {f(t['f1'])} {f(t['mcc'])} "
              f"{f(t['false_alarm_rate'])} {f(t['auc'])}")
    if "permutation_importance" in r:
        top = r["permutation_importance"]["ranking"][:5]
        print("top features (" + r["permutation_importance"]["model"] + "):",
              ", ".join(f"{x['feature']} {x['auc_drop_mean']:+.3f}" for x in top))
    print("(unweighted; Spark: use baseline_comparison/metrics.py)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", nargs="+", help=f"{list(config.PROJECTS)}, a group (vscode-pr, vscode-push) or 'all'")
    ap.add_argument("--models", nargs="+", default=list(models()), choices=list(models()))
    ap.add_argument("--no-tune", action="store_true", help="default hyper-parameters")
    ap.add_argument("--n-iter", type=int, default=20, help="randomized-search draws per model")
    ap.add_argument("--threshold-metric", choices=["f1", "mcc"], default="f1")
    ap.add_argument("--no-importance", action="store_true")
    ap.add_argument("--with-text", action="store_true", help="add Tagra's text probabilities (B1); without it: the ablation 'B1 without text'")
    ap.add_argument("--keep-mislinked", action="store_true", help="keep the mislinked VS Code bugs")
    ap.add_argument("--name", help="name of the output files (default: b1, or b1_variant for non-default runs)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    names = list(config.PROJECTS) if a.project == ["all"] else a.project
    default = not a.with_text and not a.keep_mislinked
    baseline = a.name or (NAME if default else f"{NAME}_variant")
    for p in names:
        r = run(p, a.models, not a.no_tune, a.n_iter, a.threshold_metric, not a.no_importance,
                a.with_text, a.keep_mislinked, baseline)
        show(r)


if __name__ == "__main__":
    main()