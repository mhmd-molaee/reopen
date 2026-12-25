"""Baseline B1: the reopened-bug prediction pipeline of Tagra et al. (EMSE 2022, Section 3),
re-implemented on our t* feature table (baselines/tagra_features.py).

Pipeline, as in the paper:
  1. Correlation and redundancy: AutoSpearman (Jiarpakdee et al. 2018): drop features until no
     Spearman |rho| > 0.7, keeping from each correlated pair the one less correlated with the
     rest; then drop the highest-VIF feature until every VIF < 5.
  2. Encoding: one-hot for nominal features, cyclical (sin/cos) for weekday; description and
     comment text are cleaned (URL / code / stack-trace placeholders, stop words, Porter stems),
     TF-IDF'd and turned into one probability each by a Multinomial Naive Bayes model.
  3. SMOTE (k=5, sampling_strategy="auto") on the training data only.
  4. Seven classifiers (RF, GB, LR, AdaBoost, MultinomialNB, DT, KNN), tuned on AUC over the
     ranges of the paper's Table 2.
  5. Permutation feature importance (Altmann et al. 2010), computed without SMOTE.

Two evaluation protocols:
  temporal (default, ours, paper/04_methodology.md 4.7): chronological 60/20/20 split by t*,
      hyper-parameters tuned by stratified 5-fold CV on train, decision threshold chosen on
      validation (max F1), one evaluation on test: precision, recall, F1, MCC, false-alarm
      rate, and AUC.
  cv: the paper's own protocol (10 x stratified 10-fold CV, AUC only; a project is
      "acceptable" at mean AUC >= 0.7). Uses default hyper-parameters unless --tune.
      Ignores time order, so only for comparing with the paper's numbers.

Things the paper leaves open, and what we do:
  * Naive Bayes text probabilities on the training rows are out-of-fold (5-fold), otherwise
    the classifiers would see over-fitted text scores in training only.
  * "grid search" vs. random ranges in Table 2: we use randomized search (--n-iter draws).
  * AutoSpearman's threshold is not stated: the Rnalytica default, 0.7.
  * Normalisation is not mentioned; we min-max scale (clipped) because MultinomialNB needs
    non-negative inputs and KNN is scale-sensitive. Trees are unaffected.
  * Preprocessing (steps 1-2) is fitted once on the whole training split; hyper-parameter
    search runs on the transformed matrix. Test data never touches any fitting.
  * Scott-Knott ESD ranking of importances is not ported (R only); we report the mean and
    std of the AUC drop over the permutation repeats.

Usage:
  python -m baselines.tagra_features all       # build data/features/tagra_<project>.pkl
  python -m baselines.tagra hbase              # temporal protocol, all 7 models
  python -m baselines.tagra hbase --protocol cv --models rf lr
  python -m baselines.tagra all --bugs-only    # only issuetype Bug, as in the paper
  python -m baselines.tagra all --pooled       # one model for all projects at once

Per-project (default): one model per project, trained and evaluated on that project's split.
Pooled (--pooled): each project is split 60/20/20 by its own t*, the parts are concatenated,
  `project` becomes a nominal feature, and one model with one threshold is trained. Its test
  set is the union of the per-project test sets, scored overall and per project.
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import re
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from reopen_data import config

from .tagra_features import CATEGORICAL, CYCLIC, MULTI, NUMERIC, TEXT, load_features

log = logging.getLogger(__name__)

RESULTS_DIR = config.ROOT / "results" / "baselines" / "tagra"
SPEARMAN_THRESHOLD = 0.7
VIF_THRESHOLD = 5.0
MIN_CATEGORY_FREQ = 5      # rarer reporter/fixer/status values fall into one "infrequent" column
SEED = 0


# ======================================================================= text
URL_RE = re.compile(r"https?://\S+|www\.\S+")
CODE_RE = re.compile(r"\{code[^}]*\}.*?\{code\}|\{noformat[^}]*\}.*?\{noformat\}|```.*?```", re.S)
STACK_RE = re.compile(r"(?m)^\s*(?:at\s+[\w$.<>/]+\(.*?\)|Caused by:.*|\.\.\. \d+ more|"
                      r"[\w.$]+(?:Exception|Error)(?::.*)?)\s*$")
TOKEN_RE = re.compile(r"[a-z]{2,}")


@functools.lru_cache(maxsize=None)
def _stem(w: str) -> str:
    return _stemmer().stem(w)


@functools.lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


def clean_text(s: str) -> str:
    s = CODE_RE.sub(" codetoken ", s or "")
    s = STACK_RE.sub(" stacktracetoken ", s)
    s = URL_RE.sub(" urltoken ", s).lower()
    return " ".join(_stem(w) for w in TOKEN_RE.findall(s) if w not in ENGLISH_STOP_WORDS)


# ======================================================================= AutoSpearman
def _vif(X: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.pinv(corr))


class AutoSpearman(BaseEstimator, TransformerMixin):
    """Jiarpakdee et al. (ICSME 2018) on a numeric DataFrame; keeps column order."""

    def __init__(self, spearman=SPEARMAN_THRESHOLD, vif=VIF_THRESHOLD):
        self.spearman, self.vif = spearman, vif

    def fit(self, X: pd.DataFrame, y=None):
        cols = [c for c in X.columns if X[c].nunique(dropna=True) > 1]
        self.dropped_ = {c: "constant" for c in X.columns if c not in cols}
        while len(cols) > 1:  # part 1: Spearman
            rho = X[cols].corr(method="spearman").abs().to_numpy(copy=True)  # pandas >= 3 returns a read-only array
            np.fill_diagonal(rho, 0)
            i, j = np.unravel_index(np.nanargmax(rho), rho.shape)
            if not rho[i, j] > self.spearman:
                break
            others = [k for k in range(len(cols)) if k not in (i, j)]
            mi = rho[i, others].mean() if others else 0
            mj = rho[j, others].mean() if others else 0
            drop = cols[i] if mi > mj else cols[j]
            self.dropped_[drop] = f"spearman |rho|={rho[i, j]:.2f} with {cols[j] if drop == cols[i] else cols[i]}"
            cols.remove(drop)
        while len(cols) > 1:  # part 2: VIF
            v = _vif(X[cols].to_numpy(dtype=float))
            k = int(np.argmax(v))
            if v[k] < self.vif:
                break
            self.dropped_[cols[k]] = f"VIF={v[k]:.1f}"
            cols.pop(k)
        self.selected_ = cols
        return self

    def transform(self, X):
        return X[self.selected_]


# ======================================================================= preprocessing
class TagraPreprocessor(BaseEstimator, TransformerMixin):
    """DataFrame of tagra_features columns -> dense matrix (steps 1-2 of the pipeline)."""

    def __init__(self, text_folds: int = 5, seed: int = SEED, categorical: tuple = tuple(CATEGORICAL)):
        self.text_folds, self.seed, self.categorical = text_folds, seed, categorical

    def _num(self, X):
        return X[NUMERIC].astype(float)

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **_):
        y = np.asarray(y)
        num = self._num(X)
        self.medians_ = num.median()
        num = num.fillna(self.medians_).fillna(0)
        self.autospearman_ = AutoSpearman().fit(num)
        self.onehot_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQ,
                                     sparse_output=False).fit(X[list(self.categorical)].astype(str))
        self.multi_ = {}
        for c in MULTI:
            v = CountVectorizer(tokenizer=lambda s: [t for t in s.split("|") if t], token_pattern=None,
                                lowercase=False, binary=True, min_df=MIN_CATEGORY_FREQ)
            try:
                v.fit(X[c].fillna(""))
            except ValueError:  # no value frequent enough
                v = None
            self.multi_[c] = v
        # text: TF-IDF + MultinomialNB -> P(reopen); out-of-fold on the training rows
        self.text_ = {}
        oof = {}
        n_pos = int(y.sum())
        folds = min(self.text_folds, n_pos, len(y) - n_pos)
        for c in TEXT:
            pipe = Pipeline([("tfidf", TfidfVectorizer(min_df=2, max_features=50_000)), ("nb", MultinomialNB())])
            docs = X[c + "_clean"].fillna("")
            if folds >= 2:
                cv = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
                oof[c] = cross_val_predict(pipe, docs, y, cv=cv, method="predict_proba")[:, 1]
            else:
                oof[c] = np.full(len(y), y.mean())
            self.text_[c] = pipe.fit(docs, y)
        out = self._assemble(X, num, oof)
        self.feature_names_ = out.columns.tolist()
        return out.to_numpy(dtype=float)

    def transform(self, X: pd.DataFrame):
        num = self._num(X).fillna(self.medians_).fillna(0)
        text = {c: self.text_[c].predict_proba(X[c + "_clean"].fillna(""))[:, 1] for c in TEXT}
        return self._assemble(X, num, text).to_numpy(dtype=float)

    def _assemble(self, X, num, text) -> pd.DataFrame:
        parts = [self.autospearman_.transform(num).reset_index(drop=True),
                 X[CYCLIC].astype(float).reset_index(drop=True),
                 pd.DataFrame(self.onehot_.transform(X[list(self.categorical)].astype(str)),
                              columns=self.onehot_.get_feature_names_out(list(self.categorical)))]
        for c, v in self.multi_.items():
            if v is not None:
                parts.append(pd.DataFrame(v.transform(X[c].fillna("")).toarray(),
                                          columns=[f"{c}={t}" for t in v.get_feature_names_out()]))
        parts.append(pd.DataFrame({f"{c}_nb_prob": text[c] for c in TEXT}))
        return pd.concat(parts, axis=1)


# ======================================================================= models (Table 2)
def models() -> dict[str, tuple]:
    frac = stats.uniform(0.001, 0.999)  # randuniform(0.0, 1.0); sklearn needs > 0
    return {
        "rf": (RandomForestClassifier(random_state=SEED, n_jobs=1),
               {"n_estimators": stats.randint(50, 151), "criterion": ["gini", "entropy"], "min_samples_split": frac}),
        "gb": (GradientBoostingClassifier(random_state=SEED),
               {"n_estimators": stats.randint(50, 151), "min_samples_leaf": stats.randint(1, 11)}),
        "lr": (LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED),  # liblinear shuffles
               {"penalty": ["l1", "l2"], "tol": stats.uniform(1e-5, 0.1), "C": stats.randint(1, 501)}),
        "ada": (AdaBoostClassifier(random_state=SEED), {"n_estimators": stats.randint(50, 151)}),
        "nb": (MultinomialNB(), {"alpha": stats.uniform(1e-3, 1.0)}),
        "dt": (DecisionTreeClassifier(random_state=SEED),
               {"splitter": ["best", "random"], "criterion": ["gini", "entropy"], "min_samples_split": frac}),
        "knn": (KNeighborsClassifier(),
                {"n_neighbors": stats.randint(2, 26), "weights": ["uniform", "distance"],
                 "p": stats.randint(1, 16), "metric": ["minkowski", "chebyshev"]}),
    }


def make_pipeline(clf, n_pos_fit: int, smote: bool = True) -> Pipeline:
    k = max(1, min(5, n_pos_fit - 1))
    return Pipeline([("scale", MinMaxScaler(clip=True)),
                     ("smote", SMOTE(k_neighbors=k, random_state=SEED) if smote else "passthrough"),
                     ("clf", clf)])


def fit_model(name: str, Xt, yt, tune: bool, n_iter: int, inner_folds: int = 5):
    clf, space = models()[name]
    n_pos_inner = int(yt.sum() * (inner_folds - 1) / inner_folds)
    pipe = make_pipeline(clf, n_pos_inner)
    if not tune:
        return pipe.fit(Xt, yt), {}
    search = RandomizedSearchCV(pipe, {f"clf__{k}": v for k, v in space.items()}, n_iter=n_iter, scoring="roc_auc",
                                cv=StratifiedKFold(inner_folds, shuffle=True, random_state=SEED),
                                random_state=SEED, n_jobs=-1, error_score=np.nan)
    search.fit(Xt, yt)
    return search.best_estimator_, {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}


# ======================================================================= metrics
def best_threshold(y, p, metric: str = "f1") -> float:
    cands = np.unique(np.concatenate([p, [0.5]]))
    score = f1_score if metric == "f1" else matthews_corrcoef
    vals = [score(y, p >= t, zero_division=0) if metric == "f1" else score(y, p >= t) for t in cands]
    return float(cands[int(np.argmax(vals))])


def label_metrics(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"threshold": thr, "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "mcc": matthews_corrcoef(y, yhat), "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
            "auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else None,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


# ======================================================================= permutation importance
def feature_groups(prep: TagraPreprocessor) -> dict[str, list[str]]:
    groups = {c: [c] for c in prep.autospearman_.selected_}
    groups["weekday"] = CYCLIC
    groups.update({c: [c] for c in list(prep.categorical) + MULTI})
    groups.update({c: [c + "_clean"] for c in TEXT})
    return groups


def permutation_importance(model, prep, X: pd.DataFrame, y, repeats=10, seed=SEED) -> list[dict]:
    """AUC drop when one raw feature (all its encoded columns) is shuffled."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(prep.transform(X))[:, 1])
    out = []
    for name, cols in feature_groups(prep).items():
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for c in cols:
                Xp[c] = Xp[c].to_numpy()[perm]
            drops.append(base - roc_auc_score(y, model.predict_proba(prep.transform(Xp))[:, 1]))
        out.append({"feature": name, "auc_drop_mean": float(np.mean(drops)), "auc_drop_std": float(np.std(drops))})
    return sorted(out, key=lambda r: -r["auc_drop_mean"])


# ======================================================================= protocols
def prepare(project: str, bugs_only: bool) -> pd.DataFrame:
    df = load_features(project)
    if bugs_only and project != "vscode":
        df = df[df["issuetype"] == "Bug"]
    df = df.sort_values("t_star").reset_index(drop=True)
    for c in TEXT:
        df[c + "_clean"] = df[c].map(clean_text)
    return df


def temporal_split(df: pd.DataFrame):
    n = len(df)
    a, b = int(n * 0.6), int(n * 0.8)
    return tuple(d.reset_index(drop=True) for d in (df.iloc[:a], df.iloc[a:b], df.iloc[b:]))


def _split_summary(d: pd.DataFrame) -> dict:
    return {"n": len(d), "positives": int(d["label"].sum()), "from": str(d["t_star"].min()),
            "to": str(d["t_star"].max())}


def evaluate(name: str, train, val, test, models_: list[str], tune: bool, n_iter: int, threshold_metric: str,
             importance: bool, categorical: tuple = tuple(CATEGORICAL)) -> dict:
    """Fit on train, pick the threshold on val, score test. `test` keeps a `project` column so a
    pooled model can also be scored per project (same threshold for all projects)."""
    ytr, yva, yte = (d["label"].to_numpy() for d in (train, val, test))
    split = {s: _split_summary(d) for s, d in (("train", train), ("val", val), ("test", test))}
    log.info("%s split: %s", name, json.dumps(split))
    prep = TagraPreprocessor(categorical=categorical)
    Xtr = prep.fit_transform(train, ytr)
    Xva, Xte = prep.transform(val), prep.transform(test)
    res = {"project": name, "protocol": "temporal", "split": split,
           "autospearman": {"selected": prep.autospearman_.selected_, "dropped": prep.autospearman_.dropped_},
           "n_encoded_features": len(prep.feature_names_), "models": {}}
    projects = sorted(test["project"].unique())
    for m in models_:
        t0 = time.time()
        model, params = fit_model(m, Xtr, ytr, tune, n_iter)
        pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
        thr = best_threshold(yva, pva, threshold_metric)
        r = {"params": params, "val_auc": roc_auc_score(yva, pva) if 0 < yva.sum() < len(yva) else None,
             "test": label_metrics(yte, pte, thr), "seconds": round(time.time() - t0, 1)}
        if len(projects) > 1:
            r["test_by_project"] = {p: label_metrics(yte[mask], pte[mask], thr)
                                    for p in projects for mask in [(test["project"] == p).to_numpy()]}
        res["models"][m] = r
        log.info("%s %s: %s", name, m, json.dumps(r["test"], default=float))
    best = max(res["models"], key=lambda m: res["models"][m]["val_auc"] or 0)
    res["best_model_by_val_auc"] = best
    if importance and 0 < yte.sum() < len(yte):  # paper: importance without SMOTE
        clf, _ = models()[best]
        clf.set_params(**res["models"][best]["params"])
        plain = make_pipeline(clf, int(ytr.sum()), smote=False).fit(Xtr, ytr)
        res["permutation_importance"] = {"model": best, "data": "test",
                                         "ranking": permutation_importance(plain, prep, test, yte)}
    return res


def run_temporal(project: str, names: list[str], tune: bool, n_iter: int, bugs_only: bool,
                 threshold_metric: str, importance: bool) -> dict:
    """Per-project model: trained and evaluated on one project's own split."""
    train, val, test = temporal_split(prepare(project, bugs_only))
    res = evaluate(project, train, val, test, names, tune, n_iter, threshold_metric, importance)
    res.update(bugs_only=bugs_only, tuned=tune)
    return res


def run_pooled(projects: list[str], names: list[str], tune: bool, n_iter: int, bugs_only: bool,
               threshold_metric: str, importance: bool) -> dict:
    """One model for several projects. Each project is split 60/20/20 by its own t* (so every
    project's test set is exactly the one its per-project model is scored on), then the train,
    validation and test parts are concatenated. `project` is added as a nominal feature and one
    decision threshold is chosen on the pooled validation set."""
    parts = {"train": [], "val": [], "test": []}
    for p in projects:
        for s, d in zip(parts, temporal_split(prepare(p, bugs_only))):
            parts[s].append(d.assign(project=p))
    train, val, test = (pd.concat(parts[s], ignore_index=True) for s in parts)
    name = "pooled_" + ("all" if set(projects) == set(config.PROJECTS) else
                        "jira" if set(projects) == {p for p, c in config.PROJECTS.items() if c.tracker == "jira"}
                        else "+".join(projects))
    res = evaluate(name, train, val, test, names, tune, n_iter, threshold_metric, importance,
                   categorical=tuple(CATEGORICAL) + ("project",))
    res.update(projects=projects, bugs_only=bugs_only, tuned=tune,
               split_by_project={s: {p: _split_summary(d[d["project"] == p]) for p in projects}
                                 for s, d in (("train", train), ("val", val), ("test", test))})
    return res


def run_cv(project: str, names: list[str], tune: bool, n_iter: int, bugs_only: bool,
           repeats: int, folds: int) -> dict:
    df = prepare(project, bugs_only)
    y = df["label"].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
    aucs = {n: [] for n in names}
    for k, (tr, te) in enumerate(cv.split(df, y)):
        prep = TagraPreprocessor()
        Xtr = prep.fit_transform(df.iloc[tr].reset_index(drop=True), y[tr])
        Xte = prep.transform(df.iloc[te].reset_index(drop=True))
        for n in names:
            model, _ = fit_model(n, Xtr, y[tr], tune, n_iter)
            aucs[n].append(roc_auc_score(y[te], model.predict_proba(Xte)[:, 1]))
        log.info("%s cv fold %d/%d: %s", project, k + 1, folds * repeats,
                 {n: round(a[-1], 3) for n, a in aucs.items()})
    return {"project": project, "protocol": f"cv {repeats}x{folds} stratified", "bugs_only": bugs_only, "tuned": tune,
            "n": len(df), "positives": int(y.sum()),
            "models": {n: {"auc_mean": float(np.mean(a)), "auc_median": float(np.median(a)),
                           "auc_std": float(np.std(a)), "acceptable(mean>=0.7)": bool(np.mean(a) >= 0.7)}
                       for n, a in aucs.items()}}


def _print_temporal(r: dict):
    print(f"\n== {r['project']} (temporal, bugs_only={r['bugs_only']}) "
          f"train {r['split']['train']['n']}/{r['split']['train']['positives']}+  "
          f"val {r['split']['val']['n']}/{r['split']['val']['positives']}+  "
          f"test {r['split']['test']['n']}/{r['split']['test']['positives']}+")
    print(f"{'model':5s} {'valAUC':>7s} {'P':>6s} {'R':>6s} {'F1':>6s} {'MCC':>6s} {'FAR':>6s} {'AUC':>6s}")
    f = lambda x: f"{x:6.3f}" if x is not None else "   n/a"
    for m, v in r["models"].items():
        t = v["test"]
        print(f"{m:5s} {f(v['val_auc']):>7s} {f(t['precision'])} {f(t['recall'])} {f(t['f1'])} {f(t['mcc'])} "
              f"{f(t['false_alarm_rate'])} {f(t['auc'])}")
    best = r["best_model_by_val_auc"]
    if "test_by_project" in r["models"][best]:
        print(f"per project ({best}, one threshold):")
        for p, t in r["models"][best]["test_by_project"].items():
            print(f"  {p:9s} P {f(t['precision'])} R {f(t['recall'])} F1 {f(t['f1'])} MCC {f(t['mcc'])} "
                  f"FAR {f(t['false_alarm_rate'])} AUC {f(t['auc'])}")
    if "permutation_importance" in r:
        top = r["permutation_importance"]["ranking"][:5]
        print("top features (" + r["permutation_importance"]["model"] + "):",
              ", ".join(f"{x['feature']} {x['auc_drop_mean']:+.3f}" for x in top))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", nargs="+", help=f"{list(config.PROJECTS)} or 'all'")
    ap.add_argument("--protocol", choices=["temporal", "cv"], default="temporal")
    ap.add_argument("--models", nargs="+", default=list(models()), choices=list(models()))
    ap.add_argument("--no-tune", action="store_true", help="default hyper-parameters (temporal protocol)")
    ap.add_argument("--tune", action="store_true", help="tune inside every CV fold (cv protocol; slow)")
    ap.add_argument("--n-iter", type=int, default=20, help="randomized-search draws per model")
    ap.add_argument("--bugs-only", action="store_true", help="Jira issuetype Bug only, as in the paper")
    ap.add_argument("--threshold-metric", choices=["f1", "mcc"], default="f1")
    ap.add_argument("--no-importance", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--pooled", action="store_true",
                    help="one model trained on all the listed projects at once (temporal protocol)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    names = list(config.PROJECTS) if a.project == ["all"] else a.project
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.pooled:
        if a.protocol != "temporal":
            ap.error("--pooled supports the temporal protocol only")
        r = run_pooled(names, a.models, not a.no_tune, a.n_iter, a.bugs_only, a.threshold_metric,
                       not a.no_importance)
        _print_temporal(r)
        _save(r, f"{r['project']}_temporal{'_bugs' if a.bugs_only else ''}")
        return
    for p in names:
        tag = f"{p}_{a.protocol}{'_bugs' if a.bugs_only else ''}"
        if a.protocol == "temporal":
            r = run_temporal(p, a.models, not a.no_tune, a.n_iter, a.bugs_only, a.threshold_metric,
                             not a.no_importance)
            _print_temporal(r)
        else:
            r = run_cv(p, a.models, a.tune, a.n_iter, a.bugs_only, a.repeats, a.folds)
            print(json.dumps(r["models"], indent=1))
        _save(r, tag)


def _save(r: dict, tag: str):
    out = RESULTS_DIR / f"{tag}.json"
    out.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
