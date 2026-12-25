"""Baselines B1, B2 and B3: features, shared split, models and metrics."""
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("imblearn")
pytest.importorskip("nltk")

from sklearn.metrics import f1_score

from baseline_comparison import b1, b2, b3, b3_classifier, b3_features, common, metrics
from baselines import tagra, tagra_features
from conftest import ROOT
from reopen_data import config

T = datetime(2021, 3, 1, tzinfo=timezone.utc)
PROJECTS = ["spark", "hbase", "hadoop", "cassandra", "vscode"]


# ------------------------------------------------------------------ B1 text, feature selection, metrics
def test_clean_text_uses_placeholders_and_stems():
    out = tagra.clean_text("Running tests at http://x.y {code}int a;{code}\n  at a.b.C.d(E.java:1)\nthe crashes")
    assert out.split() == ["run", "test", "urltoken", "codetoken", "stacktracetoken", "crash"]
    assert tagra.clean_text(None) == ""


def test_autospearman_drops_constant_and_correlated_columns():
    rng = np.random.default_rng(0)
    a, c = rng.normal(size=200), rng.normal(size=200)
    x = pd.DataFrame({"a": a, "a2": a * 2, "c": c, "k": 1.0})
    s = tagra.AutoSpearman().fit(x)
    assert "k" in s.dropped_ and len({"a", "a2"} & set(s.selected_)) == 1 and "c" in s.selected_


def test_threshold_and_label_metrics():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    thr = tagra.best_threshold(y, p)
    assert f1_score(y, p >= thr) == max(f1_score(y, p >= t) for t in p)
    out = tagra.label_metrics(y, p, 0.5)
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (1, 0, 1, 2) and out["auc"] == 0.75
    assert tagra.label_metrics(np.zeros(3, int), np.zeros(3), 0.5)["auc"] is None


def test_experience_counts_only_earlier_events():
    c = tagra_features.Counter()
    for day in (3, 1, 2):
        c.add("ann", datetime(2021, 1, day))
    c.add(None, T)
    assert c.freeze().count("ann", datetime(2021, 1, 3)) == 2
    assert c.count("bob", datetime(2021, 1, 3)) == 0 and c.count(None, T) == 0


def test_b1_features_ignore_bots_and_later_events(data_dirs):
    example = {"project": "hadoop", "issue_id": "1", "key": "HADOOP-1", "fix_kind": "pr", "exclude_reason": None,
               "t_star": "2021-03-03T15:00:00+00:00",
               "label": {"fix_time": "2021-03-04T00:00:00+00:00", "closure_time": None, "reopened": True},
               "inputs": {"issuetype": "Bug", "description": "two words", "priority": "Blocker", "components": ["fs", "io"],
                          "created": "2021-03-01T15:00:00+00:00", "reporter": "ann", "patch": {"files": ["a", "b"]},
                          "comments": [{"author": "Hudson", "body": "bot text"}, {"author": "bob", "body": "one two three"}]}}
    raw = {"issue": {"reporter": "ann", "created": "2021-03-01T15:00:00+00:00", "assignee": "late", "status": "Resolved",
                     "changelog": [
                         {"created": "2021-03-02T00:00:00+00:00", "items": [{"field": "priority", "from": "Major", "to": "Blocker"}]},
                         {"created": "2021-03-05T00:00:00+00:00", "items": [{"field": "assignee", "from": "cat", "to": "late"},
                                                                          {"field": "status", "from": "Open", "to": "Resolved"}]}]}}
    (config.PROCESSED_DIR / "hadoop.jsonl").write_text(json.dumps(example) + "\n", encoding="utf-8")
    (config.RAW_DIR / "hadoop").mkdir()
    (config.RAW_DIR / "hadoop" / "1.json").write_text(json.dumps(raw), encoding="utf-8")
    roster = [{"issuetype": "Bug", "reporter": "ann", "assignee": "cat", "created": "2021-01-01T00:00:00+00:00",
               "resolutiondate": d} for d in ("2021-02-01T00:00:00+00:00", "2021-04-01T00:00:00+00:00")]
    roster.append({**roster[0], "issuetype": "Task"})
    (config.ROSTER_DIR / "hadoop.jsonl").write_text("\n".join(map(json.dumps, roster)), encoding="utf-8")

    row = tagra_features.load_features("hadoop").iloc[0]
    assert (row["n_comments"], row["comment_size"], row["comment_text"]) == (1, 3, "one two three")
    assert (row["fixer"], row["last_status"], row["priority"], row["priority_changed"]) == ("cat", "Open", 5, 1)
    assert (row["reporter_experience"], row["fixer_experience"]) == (2, 1)
    assert (row["time_days"], row["n_files"], row["component"], row["time_of_day"]) == (2.0, 2, "fs|io", "afternoon")


# ------------------------------------------------------------------ shared instances and split
def _processed(project, rows):
    (config.PROCESSED_DIR / f"{project}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_the_mislinked_rule_is_the_one_of_the_llm_side(data_dirs):
    build = pytest.importorskip("context.build")
    rows = []
    for i, (fix, closed) in enumerate([("2021-02-01", "2021-02-02"), ("2020-12-31", None), ("2022-02-01", "2021-02-02"),
                                       ("2021-08-01", "2021-02-02")]):
        rows.append({"key": f"#{i}", "t_star": fix, "exclude_reason": None,
                     "label": {"closure_time": closed and closed + "T00:00:00Z"},
                     "inputs": {"created": "2021-01-01T00:00:00Z", "patch": {"kind": "commit", "created_at": fix + "T00:00:00Z"}}})
    _processed("vscode", rows)
    assert common.mislinked_keys("vscode") == {r["key"] for r in rows if build.mislinked(r)} == {"#1", "#2"}


@pytest.mark.parametrize("project", PROJECTS)
def test_committed_splits_are_complete_and_shared_by_every_baseline(project):
    split = pd.read_csv(common.SPLITS_DIR / f"{project}_split.csv", dtype={"key": str})
    assert split["key"].is_unique
    parts = common.split_with_post_excluded(project, split["key"])     # adds the post-split exclusions
    n = len(parts)
    want = ["train"] * int(n * 0.6) + ["val"] * (int(n * 0.8) - int(n * 0.6)) + ["test"] * (n - int(n * 0.8))
    order = {**common._processed_order(project), **common._post_split_excluded(project)}
    ranked = [k for _, _, k in sorted((order[k][0], order[k][1], k) for k in parts)]
    assert [parts[k] for k in ranked] == want
    assert split["split"].tolist() == [parts[k] for k in ranked if k in set(split["key"])]
    held_out = split[split["split"] != "train"]
    files = sorted(common.PRED_DIR.glob(f"b*_{project}_*.csv"))
    assert len(files) == 23         # B1 and B1 without text: 7 each; B2; B3; B3 with other classifiers: 7
    for f in files:
        pred = pd.read_csv(f, dtype={"key": str})
        assert pred["key"].tolist() == held_out["key"].tolist(), f.name
        assert pred["split"].tolist() == held_out["split"].tolist() and pred["y_true"].tolist() == held_out["label"].tolist()
        assert ((pred["score"] >= pred["threshold"]).astype(int) == pred["y_pred"]).mean() > 0.999, f.name


@pytest.mark.parametrize("group", sorted(common.GROUPS))
def test_vscode_groups_split_like_vscode_and_have_their_own_models(group):
    project, kind = common.GROUPS[group]
    whole = pd.read_csv(common.SPLITS_DIR / f"{project}_split.csv", dtype={"key": str})
    split = pd.read_csv(common.SPLITS_DIR / f"{group}_split.csv", dtype={"key": str})
    want = whole[whole["fix_kind"] == kind].reset_index(drop=True)
    assert split["key"].tolist() == want["key"].tolist() and split["split"].tolist() == want["split"].tolist()
    held_out = split[split["split"] != "train"]
    files = sorted(common.PRED_DIR.glob(f"b*_{group}_*.csv"))
    assert len(files) == 23
    for f in files:
        pred = pd.read_csv(f, dtype={"key": str})
        assert pred["key"].tolist() == held_out["key"].tolist(), f.name
        assert set(pred["fix_kind"]) == {kind}


def test_a_group_takes_its_split_from_the_whole_project(data_dirs, monkeypatch):
    rows = [{"key": f"#{i}", "t_star": f"2024-01-{i + 1:02d}T00:00:00Z", "fix_kind": "pr" if i % 3 else "commit"}
            for i in range(10)]
    feats = pd.DataFrame([{**r, "project": "vscode", "issue_id": r["key"], "label": 0,
                           **{c: "" for c in tagra_features.TEXT}} for r in rows])
    monkeypatch.setattr(common, "load_features", lambda project: feats.copy())
    monkeypatch.setattr(common, "mislinked_keys", lambda project: set())
    monkeypatch.setattr(common, "_processed_order", lambda project: {r["key"]: (r["t_star"], i) for i, r in enumerate(rows)})
    monkeypatch.setattr(common, "_post_split_excluded", lambda project: {})
    whole = {}
    for name, d in zip(("train", "val", "test"), common.temporal_split(common.load_instances("vscode"))):
        whole.update({k: name for k in d["key"]})
    for group, (_, kind) in common.GROUPS.items():
        parts = common.temporal_split(common.load_instances(group))
        got = {k: name for name, d in zip(("train", "val", "test"), parts) for k in d["key"]}
        assert got == {r["key"]: whole[r["key"]] for r in rows if r["fix_kind"] == kind}
    assert common.base_project("vscode-pr") == "vscode" and common.base_project("hbase") == "hbase"


def test_split_matches_the_llm_side_on_the_real_data():
    build = pytest.importorskip("context.build")
    if not (config.PROCESSED_DIR / "hadoop.jsonl").exists():
        pytest.skip("data/processed is not in this checkout")
    for project in PROJECTS:
        rows = build.load(project)
        ours = [(r["key"], s) for s in ("train", "val", "test") for r in build.split(rows, s)]
        ref = pd.read_csv(common.SPLITS_DIR / f"{project}_split.csv", dtype={"key": str})
        assert ours == list(zip(ref["key"], ref["split"]))


# ------------------------------------------------------------------ metrics
def test_metrics_weight_spark_negatives_only():
    df = pd.DataFrame({"project": ["spark", "spark", "hbase"], "y_true": [0, 1, 0]})
    assert metrics.weights(df, 4.0).tolist() == [4, 1, 1]
    assert metrics.weights(df.assign(weight=[2, 2, 2]), 4.0).tolist() == [2, 2, 2]


def test_label_metrics_agree_with_sklearn():
    rng = np.random.default_rng(1)
    y, yhat, w = rng.integers(0, 2, 60), rng.integers(0, 2, 60), rng.uniform(1, 5, 60)
    out = metrics.label_metrics(y, yhat, w, rng.uniform(size=60))
    assert out["f1"] == pytest.approx(f1_score(y, yhat, sample_weight=w))
    assert out["tp"] + out["fp"] + out["fn"] + out["tn"] == 60 and 0 <= out["auc_roc"] <= 1
    empty = metrics.label_metrics(np.zeros(3, int), np.zeros(3, int), np.ones(3))
    assert empty["precision"] == empty["recall"] == empty["f1"] == 0 and empty["mcc"] is None


def test_metrics_command(tmp_path, capsys):
    keys = tmp_path / "keys.txt"
    sample = pd.read_csv(common.PRED_DIR / "b3_hadoop_lr.csv", dtype={"key": str}).query("split == 'test'")["key"].head(5)
    keys.write_text("\n".join(sample), encoding="utf-8")
    metrics.main(["b3_hadoop_lr.csv", "--keys", str(keys), "--out", str(tmp_path / "m.csv")])
    assert pd.read_csv(tmp_path / "m.csv")["n"].tolist() == [5]
    with pytest.raises(SystemExit):
        metrics.main(["nothing.csv"])
    capsys.readouterr()


def test_metrics_on_the_llm_sample_use_its_weights(tmp_path):
    pred = tmp_path / "p.csv"
    pd.DataFrame({"key": ["A-1", "A-2", "A-3", "A-4"], "project": "spark", "split": "test",
                  "y_true": [1, 0, 0, 1], "y_pred": [1, 1, 0, 0]}).to_csv(pred, index=False)
    sample = tmp_path / "s.csv"
    pd.DataFrame({"key": ["A-1", "A-2", "A-3"], "sample_weight": [1.0, 10.0, 10.0]}).to_csv(sample, index=False)
    metrics.main([str(pred), "--sample", str(sample), "--out", str(tmp_path / "m.csv")])
    m = pd.read_csv(tmp_path / "m.csv").iloc[0]
    assert m["n"] == 3                                    # A-4 is not in the sample
    assert m["precision"] == pytest.approx(1 / 11)       # the false alarm weighs 10, not Spark's 4.553
    with pytest.raises(SystemExit):
        metrics.main([str(pred), "--sample", str(sample), "--keys", str(sample)])


# ------------------------------------------------------------------ B3 features
def test_small_helpers():
    assert b3_features.subsystem("a/b/c.java") == "a" and b3_features.subsystem("x") == ""
    assert b3_features.directory("a/b/c.java") == "a/b"
    assert b3_features.is_fix("Bugfix") and b3_features.is_fix("see #12") and b3_features.is_fix("SPARK-1 x")
    assert not b3_features.is_fix("Dispatch events")


def test_size_features():
    out = b3_features.size_features([("a/x", 3, 1), ("a/b/y", 4, 0), ("z.png", None, None)])
    assert (out["nf"], out["nd"], out["ns"], out["la"], out["ld"]) == (3, 3, 2, 7, 1)
    assert out["entropy"] == pytest.approx(1.0)         # 4 and 4 lines: the most even spread
    assert b3_features.size_features([("a", 5, 5)])["entropy"] == 0


def test_default_paths_work_on_any_machine():
    assert b3_features.DEFAULT_GIT == "git" and b3_features.DEFAULT_REPOS == config.REPOS_DIR


def test_b3_features_from_git(java_project, java_record, monkeypatch, tmp_path):
    repo = java_project.repo
    # Two earlier commits; a later one must not count. The fix itself is at t* and does not count either.
    repo.git("switch", "-q", "-c", "side", java_project.base)
    path = "src/main/java/app/Store.java"
    text = (repo.work / path).read_text(encoding="utf-8")
    repo.commit("by bob", {path: text + "// 1\n"}, "2021-01-30T10:00:00+00:00", author="Bob")
    repo.commit("by ann", {path: text + "// 2\n"}, "2021-02-27T10:00:00+00:00")
    repo.commit("later", {path: text + "// 3\n"}, "2021-03-02T10:00:00+00:00", author="Zed")
    repo.git("branch", "-f", "trunk", "side")
    repo.git("push", "-q", str(repo.bare), "--force", "trunk", f"{java_project.head}:refs/pull/1/head")

    java_record["inputs"]["repo_snapshot"] = {"base_sha": java_project.base, "head_sha": java_project.head}
    missing = json.loads(json.dumps(java_record))
    missing["key"] = "HADOOP-2"
    missing["inputs"]["repo_snapshot"] = {"base_sha": "f" * 40, "head_sha": None}
    nothing = json.loads(json.dumps(missing))
    nothing["key"], nothing["inputs"]["patch"]["diff"] = "HADOOP-3", ""
    _processed("hadoop", [java_record, missing, nothing])
    monkeypatch.setattr(b3_features, "FEAT_DIR", tmp_path / "features")
    rows = pd.read_csv(b3_features.build("hadoop", "git", config.REPOS_DIR, 2)).set_index("key")

    full = rows.loc["HADOOP-100"]
    assert (full["la"], full["ld"], full["nf"], full["ns"], full["fix"]) == (3, 0, 1, 1, 1)
    assert full["lt"] == text.count("\n") and full["size_source"] == "git"
    assert (full["ndev"], full["nuc"], full["age"]) == (2, 1, 2.0)          # Ann and Bob; last change on Feb 27
    assert (full["exp"], full["sexp"], full["rexp"]) == (2, 2, 2.0)         # Ann's base commit and Feb 27

    stored = rows.loc["HADOOP-2"]
    assert (stored["la"], stored["ld"], stored["size_source"]) == (3, 0, "jsonl")
    assert math.isnan(stored["lt"]) and math.isnan(stored["exp"]) and stored["ndev"] == 2
    assert rows.loc["HADOOP-3", "size_source"] == "none" and rows.loc["HADOOP-3"][["la", "ndev"]].isna().all()


def test_numstat_from_a_stored_diff():
    diff = ("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n--- old\n+++ new\n+more\n"
            "diff --git a/i.png b/i.png\nBinary files a/i.png and b/i.png differ\n")
    assert b3_features.numstat_from_diff(diff) == [("x", 2, 1), ("i.png", None, None)]


# ------------------------------------------------------------------ B3 model
def test_kamei_transform():
    x = pd.DataFrame([{"ns": 1, "nd": 2, "nf": 2, "entropy": 0.5, "la": 10, "ld": np.nan, "lt": 0, "fix": 1, "ndev": 1,
                       "age": 3, "nuc": 4, "exp": 5, "rexp": 2, "sexp": 1}], dtype=float)
    out = b3.kamei_transform(x, pd.Series({c: 7.0 for c in x.columns})).iloc[0]
    assert "nd" not in out and "rexp" not in out
    assert out["la"] == pytest.approx(math.log1p(10)) and out["ld"] == pytest.approx(math.log1p(7))
    assert out["nuc"] == pytest.approx(math.log1p(2)) and out["fix"] == 1


def test_undersampling_is_balanced_and_repeatable():
    y = np.array([1, 0, 0, 0, 1, 0])
    idx = b3.undersample(y, 0)
    assert y[idx].sum() == 2 and len(idx) == 4 and (idx == b3.undersample(y, 0)).all()


def test_stepwise_keeps_the_signal():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"signal": rng.normal(size=300), "noise": rng.normal(size=300), "constant": 1.0})
    y = (x["signal"] + rng.normal(size=300) > 0).astype(int).to_numpy()
    _, cols, aic, constant = b3.stepwise(x, y)
    assert "signal" in cols and constant == ["constant"]
    assert aic <= b3.fit_logit(x[["signal", "noise"]], y)[1] + 1e-6


# ------------------------------------------------------------------ every baseline end to end on toy data
def _toy(n=150):
    rng = np.random.default_rng(3)
    label = (rng.uniform(size=n) < 0.3).astype(int)
    rows = {"project": "hadoop", "issue_id": range(n), "key": [f"HADOOP-{i}" for i in range(n)], "issuetype": "Bug",
            "fix_kind": "pr", "t_star": [T + pd.Timedelta(days=i) for i in range(n)], "fix_time": T, "closure_time": T,
            "label": label}
    for c in tagra_features.NUMERIC + tagra_features.CYCLIC:
        rows[c] = rng.normal(size=n) + (label if c == "n_files" else 0)
    for c in tagra_features.CATEGORICAL:
        rows[c] = rng.choice(["u", "v"], n)
    rows["component"] = rng.choice(["fs", "fs|io", ""], n)
    rows["description_text"] = ["broken again crash" if y else "simple typo text" for y in label]
    rows["comment_text"] = rng.choice(["fine thing", "bad thing"], n)
    return pd.DataFrame(rows)


def test_b1_b2_and_b3_run_end_to_end(data_dirs, monkeypatch, tmp_path, capsys):
    df = _toy()
    df.to_pickle(config.FEATURES_DIR / "tagra_hadoop.pkl")
    _processed("hadoop", [{"key": k, "t_star": t.isoformat(), "exclude_reason": None, "inputs": {"summary": "title"}}
                          for k, t in zip(df["key"], df["t_star"])])
    out = tmp_path / "output"
    monkeypatch.setattr(common, "PRED_DIR", out / "predictions")
    monkeypatch.setattr(common, "SUMMARY_DIR", out / "summaries")
    monkeypatch.setattr(common, "SPLITS_DIR", out / "splits")
    monkeypatch.setattr(b3, "SPLITS_DIR", out / "splits")
    monkeypatch.setattr(b3, "FEAT_DIR", out / "features")
    monkeypatch.setattr(b2, "COEF_DIR", out / "coefficients")
    rng = np.random.default_rng(5)
    (out / "features").mkdir(parents=True)
    feats = pd.DataFrame({c: rng.integers(0, 9, len(df)) + (3 * df["label"] if c == "la" else 0) for c in b3.FEATURES})
    feats.loc[3, "lt"] = np.nan
    feats.assign(key=df["key"], size_source="git").to_csv(out / "features" / "b3_hadoop.csv", index=False)

    b1.main(["hadoop", "--with-text", "--no-tune", "--models", "lr", "dt", "--name", "b1"])
    b2.main(["hadoop", "--no-tune"])
    b3.run("hadoop")
    b3_classifier.run("hadoop", ["nb"])
    capsys.readouterr()

    split = pd.read_csv(out / "splits" / "hadoop_split.csv")
    assert split["split"].value_counts().to_dict() == {"train": 90, "val": 30, "test": 30}
    for name in ("b1_hadoop_lr", "b1_hadoop_dt", "b2_hadoop_lr", "b3_hadoop_lr", "b3_classifier_hadoop_nb"):
        pred = pd.read_csv(out / "predictions" / f"{name}.csv")
        assert pred["key"].tolist() == split["key"].tolist()[90:] and pred["score"].between(0, 1).all()
    assert json.loads((out / "summaries" / "b2_hadoop.json").read_text())["models"]["lr"]["val_auc"] > 0.9
    words = pd.read_csv(out / "coefficients" / "b2_hadoop.csv").query("field == 'title_description'").set_index("word")["coef"]
    assert words["crash"] > 0 > words["typo"]

    split.iloc[::-1].to_csv(out / "splits" / "hadoop_split.csv", index=False)
    with pytest.raises(ValueError, match="split differs"):
        b3.run("hadoop")


def test_test_rows_do_not_influence_the_training(monkeypatch):
    """Changing the test part must not change what is predicted for validation."""
    train, val, test = common.temporal_split(_toy().assign(description_text_clean="a", comment_text_clean="b"))
    y = train["label"].to_numpy()
    prep = b1.Preprocessor()
    prep.fit_transform(train, y)
    before = prep.transform(val)
    prep.transform(test.assign(n_files=1e9, reporter="never seen"))
    assert (prep.transform(val) == before).all()
    assert len(train) + len(val) + len(test) == 150


# ------------------------------------------------------------------ instances for the LLM systems
def _split_file(folder, project, n, reopened):
    pd.DataFrame({"key": [f"K-{i}" for i in range(n)], "project": project, "fix_kind": "pr",
                  "label": [int(i < reopened) for i in range(n)], "split": "val"}
                 ).to_csv(folder / f"{project}_split.csv", index=False)


def test_llm_sample_keeps_all_positives_and_its_weights_restore_the_split(monkeypatch, tmp_path):
    from baseline_comparison import llm_sample
    from evaluation.metrics import evaluate
    from fakes import make_result

    monkeypatch.setattr(llm_sample, "SPLITS_DIR", tmp_path)
    monkeypatch.setattr(common, "_post_split_excluded", lambda project: {})    # toy splits, not the real data
    monkeypatch.setattr(common, "post_split_excluded_labels", lambda project: {})
    for project in ("hbase", "spark"):
        _split_file(tmp_path, project, 100, 10)
        out = llm_sample.sample_project(project, 4, 0, "val")
        assert out["label"].sum() == 10 and len(out) == 50
        assert out.equals(llm_sample.sample_project(project, 4, 0, "val"))
        assert out["sampling_weight"].sum() == pytest.approx(100)
        rows = [make_result(instance_id=r.key, project=project, ground_truth=r.label, final_label="reopen",
                            sample_weight=r.sample_weight) for r in out.itertuples()]
        block = evaluate(rows, reweight_spark=True).by_project[project]     # must not be weighted twice
        assert block.fp == pytest.approx(90 * (llm_sample.SPARK_NEG_WEIGHT if project == "spark" else 1))
    _split_file(tmp_path, "hadoop", 12, 10)
    assert len(llm_sample.sample_project("hadoop", 4, 0, "val")) == 12      # fewer negatives than asked for


@pytest.mark.parametrize("name", ["val", "test"])
def test_committed_llm_samples_match_the_splits(name):
    from baseline_comparison import llm_sample

    got = pd.read_csv(llm_sample.SAMPLE_DIR / f"llm_{name}_sample.csv", dtype={"key": str})
    for project in llm_sample.PROJECTS:
        want = llm_sample.sample_project(project, 4, 0, name)
        mine = got[got["project"] == project].reset_index(drop=True)
        assert mine["key"].tolist() == want["key"].tolist() and mine["label"].tolist() == want["label"].tolist()
        keys = f"{project}{'' if name == 'test' else '_val'}_keys.txt"
        assert (llm_sample.SAMPLE_DIR / keys).read_text(encoding="utf-8").split("\n")[:-1] == want["key"].tolist()


def test_instances_excluded_after_the_split_do_not_move_the_boundaries():
    build = pytest.importorskip("context.build")
    rows = [{"key": f"K-{i}", "t_star": f"2024-01-{i + 1:02d}", "exclude_reason": None} for i in range(10)]
    rows[1]["exclude_reason"] = "reopen_environment"
    rows[8]["exclude_reason"] = "reopen_environment"
    keys = lambda name: [r["key"] for r in build.split(rows, name)]
    assert keys("train") == ["K-0", "K-2", "K-3", "K-4", "K-5"]
    assert keys("val") == ["K-6", "K-7"] and keys("test") == ["K-9"]
    df = pd.DataFrame({"key": ["A", "B", "C"], "_split": ["train", "test", "val"]})
    train, val, test = common.temporal_split(df)
    assert list(train.key) == ["A"] and list(val.key) == ["C"] and list(test.key) == ["B"]
    assert "_split" not in train.columns
