"""B2 (Methodology 4.6): ReopenPredictor-style TF-IDF + logistic regression: B1 extended with
the raw bag of words, not a re-implementation of Xia et al. (from discussions with Mohammad).

  python -m baseline_comparison.b2 all
  python -m baseline_comparison.b2 hadoop --no-importance

What is the same as B1 (baseline_comparison/b1.py):
  * the instance set and split of baseline_comparison/common.py;
  * the metadata pipeline: b1.Preprocessor without the Naive Bayes text probabilities
    (AutoSpearman on the metadata only, one-hot, cyclical weekday, component), fitted on train;
  * min-max scaling (clip=True) of the metadata inside the tuning pipeline, so that it is
    refitted in every CV fold, as baselines/tagra.py make_pipeline does for B1;
  * randomized search with 20 draws, stratified 5-fold CV on train, AUC; SEED;
  * decision threshold = max F1 on validation; one prediction file (val + test);
  * permutation importance on test with b1.permutation_importance (10 repeats): the
    metadata features one by one as in B1, plus the two text fields, each as one group.

What B2 adds or changes (from discussions with Mohammad):
  * no NB text probabilities; instead two TF-IDF matrices, one over title + description,
    one over the comments (human comments up to t*, as in the feature table): min_df=2,
    max_features=50_000, unigrams, B1's clean_text(). The title is inputs.summary of
    data/processed/<project>.jsonl (the title at t*), joined before the description by a newline;
  * scaled metadata and TF-IDF stacked with scipy.sparse.hstack into one
    LogisticRegression(solver="liblinear", class_weight="balanced"); no SMOTE;
  * search space: penalty in {l1, l2}, C ~ loguniform(1e-3, 1e2), tol default.

Extra output: output/coefficients/<name>_<project>.csv, every word whose coefficient in the
selected model is not exactly 0 (field, word, coef), sorted by |coef|. Positive = higher
reopen risk.

Metrics printed here are unweighted; Spark needs reweighting (baseline_comparison/metrics.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from reopen_data import config
from baselines.tagra import SEED, best_threshold, clean_text, label_metrics

from . import common
from .b1 import Preprocessor, permutation_importance

log = logging.getLogger(__name__)
NAME = "b2"
MODEL = "lr"
COEF_DIR = common.OUT_DIR / "coefficients"

# raw text column -> cleaned column fed to TF-IDF
TEXT_FIELDS = {"title_description": "b2_title_description_clean", "comment": "b2_comment_clean"}


def load_titles(project: str) -> dict[str, str]:
    """key -> issue title at t* (inputs.summary) of the instances used in data/processed."""
    out = {}
    with open(config.PROCESSED_DIR / f"{project}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("exclude_reason"):
                out[r["key"]] = (r["inputs"] or {}).get("summary") or ""
    return out


def load(project: str, keep_mislinked: bool) -> pd.DataFrame:
    df = common.load_instances(project, keep_mislinked)
    titles = load_titles(common.base_project(project))
    missing = int((~df["key"].isin(titles.keys())).sum())
    if missing:
        raise ValueError(f"{project}: {missing} instances have no title in data/processed")
    desc = df["key"].map(titles) + "\n" + df["description_text"].fillna("")
    return df.assign(**{TEXT_FIELDS["title_description"]: desc.map(clean_text),
                        TEXT_FIELDS["comment"]: df["comment_text"].fillna("").map(clean_text)})


class Features:
    """Unscaled B2 input: B1's metadata matrix (dense) followed by the two TF-IDF matrices.
    Has transform() and groups() like b1.Preprocessor, so b1.permutation_importance works on it."""

    def fit_transform(self, X: pd.DataFrame, y):
        self.meta_ = Preprocessor(use_text=False)
        M = self.meta_.fit_transform(X, y)
        self.n_meta_ = M.shape[1]
        self.tfidf_ = {f: TfidfVectorizer(min_df=2, max_features=50_000).fit(X[c]) for f, c in TEXT_FIELDS.items()}
        return self._stack(M, X)

    def transform(self, X: pd.DataFrame):
        return self._stack(self.meta_.transform(X), X)

    def _stack(self, M, X):
        return sparse.hstack([sparse.csr_matrix(M)] + [self.tfidf_[f].transform(X[c]) for f, c in TEXT_FIELDS.items()],
                             format="csr")

    def groups(self) -> dict[str, list[str]]:
        g = self.meta_.groups()  # B1's metadata features, one by one
        g.update({f + "_text": [c] for f, c in TEXT_FIELDS.items()})
        return g

    def vocabularies(self) -> dict[str, np.ndarray]:
        return {f: v.get_feature_names_out() for f, v in self.tfidf_.items()}


class ScaleMetadata(BaseEstimator, TransformerMixin):
    """MinMaxScaler(clip=True), as in baselines/tagra.py make_pipeline, on the first n columns
    (the metadata) only; the TF-IDF columns are passed through unchanged."""

    def __init__(self, n: int = 0):
        self.n = n

    def fit(self, X, y=None):
        self.scaler_ = MinMaxScaler(clip=True).fit(sparse.csr_matrix(X)[:, :self.n].toarray())
        return self

    def transform(self, X):
        X = sparse.csr_matrix(X)
        M = sparse.csr_matrix(self.scaler_.transform(X[:, :self.n].toarray()))
        return sparse.hstack([M, X[:, self.n:]], format="csr")


def fit_model(Xt, yt, n_meta: int, tune: bool, n_iter: int, inner_folds: int = 5):
    clf = LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced", random_state=SEED)
    pipe = Pipeline([("scale", ScaleMetadata(n_meta)), ("clf", clf)])
    if not tune:
        return pipe.fit(Xt, yt), {}
    space = {"clf__penalty": ["l1", "l2"], "clf__C": stats.loguniform(1e-3, 1e2)}
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="roc_auc",
                                cv=StratifiedKFold(inner_folds, shuffle=True, random_state=SEED),
                                random_state=SEED, n_jobs=-1, error_score=np.nan)
    search.fit(Xt, yt)
    return search.best_estimator_, {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}


def save_coefficients(name: str, project: str, model: Pipeline, feats: Features) -> tuple[str, int]:
    coef = model.named_steps["clf"].coef_[0][feats.n_meta_:]
    rows, start = [], 0
    for field, vocab in feats.vocabularies().items():
        c = coef[start:start + len(vocab)]
        rows.append(pd.DataFrame({"field": field, "word": vocab, "coef": c}))
        start += len(vocab)
    df = pd.concat(rows, ignore_index=True)
    df = df[df["coef"] != 0]
    df = df.reindex(df["coef"].abs().sort_values(ascending=False).index)
    COEF_DIR.mkdir(parents=True, exist_ok=True)
    path = COEF_DIR / f"{name}_{project}.csv"
    df.to_csv(path, index=False)
    return str(path), len(df)


def run(project: str, tune: bool, n_iter: int, threshold_metric: str, importance: bool, keep_mislinked: bool,
        name: str) -> dict:
    t0 = time.time()
    df = load(project, keep_mislinked)
    train, val, test = common.temporal_split(df)
    if not keep_mislinked:  # the official split is the one on the shared instance set
        common.export_split(project, train, val, test)
    split = {"train": common.split_summary(train), "val": common.split_summary(val),
             "test": common.split_summary(test)}
    log.info("%s split: %s", project, json.dumps(split))

    ytr, yva, yte = (d["label"].to_numpy() for d in (train, val, test))
    feats = Features()
    Xtr = feats.fit_transform(train, ytr)
    Xva, Xte = feats.transform(val), feats.transform(test)
    model, params = fit_model(Xtr, ytr, feats.n_meta_, tune, n_iter)
    pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
    thr = best_threshold(yva, pva, threshold_metric)
    common.save_predictions(name, project, MODEL, {"val": (val, pva), "test": (test, pte)}, thr)
    coef_path, n_words = save_coefficients(name, project, model, feats)
    res = {"baseline": name, "project": project, "keep_mislinked": keep_mislinked, "tuned": tune, "split": split,
           "autospearman": {"selected": feats.meta_.autospearman_.selected_,
                            "dropped": feats.meta_.autospearman_.dropped_},
           "n_features": {"metadata": feats.n_meta_,
                          **{f: len(v) for f, v in feats.vocabularies().items()}},
           "models": {MODEL: {"params": params,
                              "val_auc": roc_auc_score(yva, pva) if 0 < yva.sum() < len(yva) else None,
                              "test_unweighted": label_metrics(yte, pte, thr)}},
           "coefficients": {"file": coef_path, "n_nonzero_words": n_words}}
    log.info("%s %s: %s", project, MODEL, json.dumps(res["models"][MODEL]["test_unweighted"], default=float))
    if importance and 0 < yte.sum() < len(yte):
        res["permutation_importance"] = {"model": MODEL, "data": "test",
                                         "ranking": permutation_importance(model, feats, test, yte)}
    res["seconds"] = round(time.time() - t0, 1)
    common.save_summary(name, project, res)
    return res


def show(r: dict):
    s, m = r["split"], r["models"][MODEL]
    print(f"\n== {r['baseline']} {r['project']}  "
          f"train {s['train']['n']}/{s['train']['positives']}+  "
          f"val {s['val']['n']}/{s['val']['positives']}+  test {s['test']['n']}/{s['test']['positives']}+  "
          f"features: {r['n_features']}  params: {m['params']}")
    print(f"{'model':5s} {'valAUC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'MCC':>6s} {'FAR':>6s} {'AUC':>6s}")
    f = lambda x: f"{x:6.3f}" if x is not None else "   n/a"
    t = m["test_unweighted"]
    print(f"{MODEL:5s} {f(m['val_auc']):>7s} {f(t['precision'])} {f(t['recall'])} {f(t['f1'])} {f(t['mcc'])} "
          f"{f(t['false_alarm_rate'])} {f(t['auc'])}")
    print(f"non-zero word coefficients: {r['coefficients']['n_nonzero_words']} -> {r['coefficients']['file']}")
    if "permutation_importance" in r:
        top = r["permutation_importance"]["ranking"][:5]
        print("top features:", ", ".join(f"{x['feature']} {x['auc_drop_mean']:+.3f}" for x in top))
    print(f"({r['seconds']} s; unweighted; Spark: use baseline_comparison/metrics.py)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", nargs="+", help=f"{list(config.PROJECTS)}, a group (vscode-pr, vscode-push) or 'all'")
    ap.add_argument("--no-tune", action="store_true", help="default hyper-parameters")
    ap.add_argument("--n-iter", type=int, default=20, help="randomized-search draws")
    ap.add_argument("--threshold-metric", choices=["f1", "mcc"], default="f1")
    ap.add_argument("--no-importance", action="store_true")
    ap.add_argument("--keep-mislinked", action="store_true", help="keep the mislinked VS Code bugs")
    ap.add_argument("--name", help="name of the output files (default: b2, or b2_variant with --keep-mislinked)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    names = list(config.PROJECTS) if a.project == ["all"] else a.project
    name = a.name or (NAME if not a.keep_mislinked else f"{NAME}_variant")
    for p in names:
        show(run(p, not a.no_tune, a.n_iter, a.threshold_metric, not a.no_importance, a.keep_mislinked, name))


if __name__ == "__main__":
    main()