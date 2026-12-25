"""Publication tables for B1-B5 and RAG, plus the baseline loaders."""
import json
from pathlib import Path

import pytest

from evaluation.__main__ import main
from evaluation.report import load_baselines, load_tagra_results, write_report
from evaluation.tables import latex_comparison, markdown_comparison

from fakes import make_result

ROOT = Path(__file__).resolve().parents[1]


def _rows():
    from evaluation.tables import ScoreRow

    return [
        ScoreRow("B1", "spark", 0.111, 0.222, 0.100, 0.010),
        ScoreRow("B1", "hbase", 0.333, 0.444, 0.500, 0.050),
        ScoreRow("B2", "spark", 0.200, 0.200, 0.200, 0.020),
        ScoreRow("B2", "hbase", 0.400, 0.400, 0.400, 0.040),
        ScoreRow("B5", "spark", 0.500, 0.500, 0.500, 0.250),
        ScoreRow("B5", "hbase", 0.700, 0.700, 0.700, 0.350),
        ScoreRow("RAG", "spark", 0.800, 0.600, 0.800, 0.450),
        ScoreRow("RAG", "hbase", 0.600, 0.900, 0.600, 0.550),
    ]


def test_markdown_and_latex_tables_include_all_methods():
    rows = _rows()
    markdown = markdown_comparison(rows, caption="Spark reweighted to 1.17% prevalence")
    latex = latex_comparison(rows, caption="Spark reweighted to 1.17% prevalence")
    for name in ("B1", "B2", "B5", "RAG"):
        assert name in markdown
        assert name in latex
    assert "Macro average" in markdown
    assert "Macro average" in latex
    assert "Apache Spark" in markdown
    assert "Apache HBase" in markdown
    # B1 F1 macro is (0.100 + 0.500) / 2.
    assert "0.300" in markdown
    assert "0.300" in latex
    assert r"\toprule" in latex
    assert r"\midrule" in latex
    assert r"\bottomrule" in latex
    assert r"\begin{tabular}" in latex
    assert r"1.17\%" in latex
    assert "1.17%" in markdown


def test_write_report_combines_llm_rows_with_dummy_baselines(tmp_path):
    from evaluation.tables import ScoreRow

    rag = tmp_path / "rag.jsonl"
    diff = tmp_path / "diff.jsonl"
    rag.write_text(
        make_result(
            instance_id="s1",
            project="spark",
            ground_truth=1,
            final_label="reopen",
            mode="rag",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    diff.write_text(
        make_result(
            instance_id="s1",
            project="spark",
            ground_truth=1,
            final_label="no_reopen",
            mode="diff_only",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    baselines = [
        ScoreRow("B1", "spark", 0.071, 0.714, 0.128, 0.029),
        ScoreRow("B2", "spark", 0.100, 0.400, 0.160, 0.050),
    ]
    out = write_report(tmp_path / "eval", rag_path=rag, diff_only_path=diff, baselines=baselines)
    markdown = (out / "comparison.md").read_text(encoding="utf-8")
    latex = (out / "comparison.tex").read_text(encoding="utf-8")
    for name in ("B1", "B2", "B5", "RAG"):
        assert name in markdown
        assert name in latex
    assert "Hallucinated citation rate" in markdown
    assert "evidence_status = insufficient" in markdown
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "rag" in saved and "diff_only" in saved
    assert any(row["method"] == "RAG" for row in saved["comparison"])


def test_tagra_loader_uses_the_model_chosen_on_validation():
    directory = ROOT / "results" / "baselines" / "tagra"
    if not directory.is_dir():
        pytest.skip("Tagra results are not in this checkout")
    rows = load_tagra_results(directory)
    assert {row.project for row in rows} >= {"spark", "hbase", "hadoop", "cassandra", "vscode"}
    spark = json.loads((directory / "spark_temporal.json").read_text(encoding="utf-8"))
    chosen = spark["models"][spark["best_model_by_val_auc"]]["test"]
    got = next(row.f1 for row in rows if row.project == "spark")
    assert got == pytest.approx(chosen["f1"])
    assert all(row.method == "B1" for row in rows)


def _write(path, *results):
    path.write_text("".join(row.model_dump_json() + "\n" for row in results), encoding="utf-8")
    return path


def test_report_has_a_row_for_b4_and_rejects_the_wrong_mode(tmp_path):
    b4 = _write(tmp_path / "b4.jsonl", make_result(instance_id="s1", project="hbase", mode="b4", ground_truth=1,
                                                   final_label="reopen"))
    out = write_report(tmp_path / "out", b4_path=b4)
    assert "| B4 | Apache HBase | 1.000 |" in (out / "comparison.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="holds mode b4, expected rag"):
        write_report(tmp_path / "out", rag_path=b4)
    with pytest.raises(ValueError, match="at least one"):
        write_report(tmp_path / "out")


def _baseline(folder, name, summary, rows):
    (folder / "summaries").mkdir(parents=True, exist_ok=True)
    (folder / "predictions").mkdir(exist_ok=True)
    (folder / "summaries" / f"{name}.json").write_text(json.dumps(summary), encoding="utf-8")
    for model, labels in rows.items():
        text = "key,split,y_true,y_pred\n" + "".join(f"k{i},{s},{t},{p}\n" for i, (s, t, p) in enumerate(labels))
        (folder / "predictions" / f"{name}_{model}.csv").write_text(text, encoding="utf-8")


def test_load_baselines_chooses_on_validation_and_weights_spark(tmp_path):
    # rf is better on test, but nb was better on validation, so nb is reported.
    good = [("val", 1, 0), ("test", 1, 1), ("test", 0, 0), ("test", 0, 0)]
    poor = [("val", 1, 1), ("test", 1, 1), ("test", 0, 1), ("test", 0, 0)]
    models = {"rf": {"val_auc": 0.5}, "nb": {"val_auc": 0.9}}
    _baseline(tmp_path, "b1_spark", {"models": models}, {"rf": good, "nb": poor})
    _baseline(tmp_path, "b1_hbase", {"models": {"rf": {"val_auc": None}}}, {"rf": poor})
    _baseline(tmp_path, "b3_hbase", {"model": "lr"}, {"lr": good})
    rows = {(row.method, row.project): row for row in load_baselines(tmp_path)}
    assert set(rows) == {("B1", "spark"), ("B1", "hbase"), ("B3", "hbase")}
    assert rows["B1", "spark"].precision == pytest.approx(1 / (1 + 13659 / 3000))
    assert rows["B1", "hbase"].precision == pytest.approx(0.5)
    assert rows["B3", "hbase"].f1 == 1.0
    raw = {(row.method, row.project): row for row in load_baselines(tmp_path, reweight_spark=False)}
    assert raw["B1", "spark"].precision == pytest.approx(0.5)
    with pytest.raises(ValueError, match="no baseline summaries"):
        load_baselines(tmp_path / "nothing")


def test_committed_baselines_match_their_own_metrics_table():
    """The table in the repository and the report must agree for every baseline and project."""
    import csv

    output = ROOT / "baseline_comparison" / "output"
    with (output / "metrics_overall.csv").open(encoding="utf-8", newline="") as handle:
        table = {row["system"]: row for row in csv.DictReader(handle)}
    prefix = {"B1": "b1", "B1 (no text)": "b1_no_text", "B2": "b2"}
    rows = [row for row in load_baselines(output) if row.method in prefix]
    assert len(rows) == 15
    for row in rows:
        candidates = [t for name, t in table.items() if name.rsplit("_", 1)[0] == f"{prefix[row.method]}_{row.project}"]
        assert any(float(t["f1"]) == pytest.approx(row.f1) and float(t["mcc"]) == pytest.approx(row.mcc)
                   for t in candidates)


def test_report_command(tmp_path, capsys):
    output = ROOT / "baseline_comparison" / "output"
    assert main(["report", "--baselines", str(output), "--out", str(tmp_path / "r")]) == 0
    text = (tmp_path / "r" / "comparison.md").read_text(encoding="utf-8")
    assert "B3 (other classifiers)" in text and "Macro average" in text
    for bad in ([], ["--baselines", "x", "--b1", "y"]):
        with pytest.raises(SystemExit):
            main(["report", *bad, "--out", str(tmp_path / "r")])
    capsys.readouterr()
