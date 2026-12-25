"""RQ2 sampling quotas, Fleiss' kappa, and the rating-file checks."""
import json
from pathlib import Path

import pytest

from rq2.agreement import accuracy, fleiss_kappa, wilson_interval
from rq2.sample import allocate, assign_cases, draw, write_sample
from rq2.score import read_ratings, score
from fakes import make_result, verdict


def test_fleiss_kappa_matches_a_hand_computed_table():
    # 3 cases, 4 raters, categories A and B.
    # P_i = 1, 1/2, 1/3. P_bar = 11/18. p = (3/4, 1/4). P_e = 5/8.
    # kappa = (11/18 - 5/8) / (3/8) = -1/27.
    table = [
        [4, 0],
        [3, 1],
        [2, 2],
    ]
    assert fleiss_kappa(table) == pytest.approx(-1 / 27)


def test_wilson_interval_for_thirteen_of_eighteen():
    lo, hi = wilson_interval(13, 18)
    assert lo == pytest.approx(0.491, abs=0.001)
    assert hi == pytest.approx(0.875, abs=0.001)


def test_allocate_keeps_the_floor_and_the_total():
    available = {"spark": 9, "hbase": 21, "hadoop": 11, "cassandra": 2, "vscode": 115}
    quotas = allocate(available, 30)
    assert sum(quotas.values()) == 30
    assert all(quotas[project] >= 2 for project in available)
    assert quotas["vscode"] > quotas["hbase"] > quotas["cassandra"]
    assert all(quotas[project] <= available[project] for project in available)


def test_draw_and_assignment_are_deterministic():
    frame = []
    for project, count in (("spark", 6), ("hbase", 6), ("hadoop", 6), ("cassandra", 4), ("vscode", 8)):
        for i in range(count):
            frame.append({"instance_id": f"{project}-{i}", "project": project})
    first = draw(frame, n=10, seed=0)
    second = draw(frame, n=10, seed=0)
    assert first == second
    assert len(first) == 10
    raters = ["ada", "bob", "cam", "dee"]
    overlap, unique = assign_cases(first, raters, overlap_n=2, unique_per_rater=2, seed=0)
    again = assign_cases(first, raters, overlap_n=2, unique_per_rater=2, seed=0)
    assert (overlap, unique) == again
    overlap_ids = {row["instance_id"] for row in overlap}
    unique_ids = [row["instance_id"] for rows in unique.values() for row in rows]
    assert len(overlap_ids) == 2
    assert len(unique_ids) == 8
    assert overlap_ids.isdisjoint(unique_ids)
    assert set(unique_ids) | overlap_ids == {row["instance_id"] for row in first}


def _flagged(instance_id: str, project: str, **overrides):
    fields = dict(
        instance_id=instance_id,
        project=project,
        ground_truth=1,
        final_label="reopen",
        verdict=verdict(explanation="The patch leaves the reported failure unhandled."),
    )
    fields.update(overrides)
    return make_result(**fields)


def test_sample_keeps_only_flagged_failures(tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    rows = {
        "hbase": [
            _flagged("hbase-HBASE-1", "hbase"),
            _flagged("hbase-HBASE-2", "hbase", final_label="no_reopen"),
            _flagged("hbase-HBASE-3", "hbase", ground_truth=0),
        ],
    }
    # The other projects need a file too; one flagged failure each is enough for this check
    # only if n is small. write_sample asks for the default 30, so give each project
    # enough flagged failures and ask for a smaller n through write_sample.
    for project, key in (
        ("spark", "SPARK"),
        ("hadoop", "HADOOP"),
        ("cassandra", "CASSANDRA"),
        ("vscode", "1"),
    ):
        rows[project] = [
            _flagged(f"{project}-{key}-{i}" if project != "vscode" else f"vscode-{i}", project)
            for i in range(8)
        ]
    rows["hbase"].extend(_flagged(f"hbase-HBASE-{i}", "hbase") for i in range(10, 18))
    for project, project_rows in rows.items():
        path = results / f"{project}_test_rag_luna.jsonl"
        path.write_text("".join(row.model_dump_json() + "\n" for row in project_rows), encoding="utf-8")

    monkeypatch.setattr("rq2.sample.PROCESSED_DIR", tmp_path / "missing")
    out = tmp_path / "rq2"
    manifest = write_sample(
        out,
        results_dir=results,
        n=10,
        seed=0,
        raters=["ada", "bob", "cam", "dee"],
        overlap_n=2,
        unique_per_rater=2,
    )
    keys = {row["key"] for row in manifest["reported"]}
    assert "HBASE-2" not in keys
    assert "HBASE-3" not in keys
    assert manifest["n_reported"] == 10
    assert manifest["n_overlap"] == 2
    ada = (out / "ratings_ada.csv").read_text(encoding="utf-8").splitlines()
    assert len(ada) == 1 + 2 + 2
    packet = next((out / "packets").glob("RQ2-*.md")).read_text(encoding="utf-8")
    assert "Explanation" in packet
    assert "tracker" in packet


def test_score_requires_the_same_cases_and_known_labels(tmp_path):
    good = tmp_path / "ratings_ada.csv"
    good.write_text("case_id,label,note\nRQ2-01,correct,\nRQ2-02,partial,close\n", encoding="utf-8")
    assert read_ratings(good) == {"RQ2-01": "correct", "RQ2-02": "partial"}

    bad = tmp_path / "ratings_bob.csv"
    bad.write_text("case_id,label,note\nRQ2-01,maybe,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        read_ratings(bad)

    manifest = {
        "raters": ["ada", "bob", "cam", "dee"],
        "overlap": ["RQ2-01", "RQ2-02"],
        "unique": {
            "ada": ["RQ2-03"],
            "bob": ["RQ2-04"],
            "cam": ["RQ2-05"],
            "dee": ["RQ2-06"],
        },
    }
    ratings = {
        "ada": {"RQ2-01": "correct", "RQ2-02": "incorrect", "RQ2-03": "correct"},
        "bob": {"RQ2-01": "correct", "RQ2-02": "partial", "RQ2-04": "partial"},
        "cam": {"RQ2-01": "partial", "RQ2-02": "incorrect", "RQ2-05": "incorrect"},
        "dee": {"RQ2-01": "correct", "RQ2-02": "incorrect", "RQ2-06": "unjudgeable"},
    }
    report = score(ratings, manifest)
    assert report["n_overlap"] == 2
    assert report["n_cases"] == 6
    assert report["fleiss_kappa"] is not None
    assert "accuracy" not in report

    judged = score(ratings, manifest, {"RQ2-01": "correct", "RQ2-02": "incorrect"})
    assert judged["accuracy"]["n_correct"] == 2
    assert judged["accuracy"]["n_cases"] == 6
    assert judged["accuracy"]["n_unjudgeable"] == 1


def test_accuracy_drops_unjudgeable_cases():
    block = accuracy({"a": "correct", "b": "partial", "c": "unjudgeable", "d": "incorrect"})
    assert block["n_judgeable"] == 3
    assert block["n_unjudgeable"] == 1
    assert block["strict_accuracy"] == pytest.approx(1 / 3)
    assert block["correct_or_partial_rate"] == pytest.approx(2 / 3)
