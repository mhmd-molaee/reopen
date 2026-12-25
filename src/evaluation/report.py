"""Build the evaluation bundle: metrics JSON, Markdown, and LaTeX.

Spark rows for the LLM methods are reweighted to the natural prevalence when
the result file has not already set ``sample_weight``. ``load_baselines``
scores the prediction files of ``baseline_comparison`` with the same weight.
When a baseline has several classifiers, its row is the one with the best
*validation* AUC: choosing by a test score would be selection on the test set.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from predictor.schemas import PROJECTS, SPARK_NEGATIVE_WEIGHT

from .metrics import Evaluation, classification_metrics, evaluate, load_results
from .tables import ScoreRow, latex_comparison, markdown_comparison, ordered_rows


# file prefix in baseline_comparison/output -> name in the tables
BASELINES = {
    "b1": "B1",
    "b1_no_text": "B1 (no text)",
    "b2": "B2",
    "b3": "B3",
    "b3_classifier": "B3 (other classifiers)",
}


def write_report(
    out_dir: Path | str,
    *,
    rag_path: Path | str | None = None,
    diff_only_path: Path | str | None = None,
    b4_path: Path | str | None = None,
    baselines: list[ScoreRow] | None = None,
    reweight_spark: bool = True,
    caption: str | None = None,
) -> Path:
    """Write ``comparison.md``, ``comparison.tex``, and ``metrics.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sections: list[str] = ["# Reopen risk prediction", ""]
    footnote = (
        f"In Spark, each never-reopened issue counts {SPARK_NEGATIVE_WEIGHT:.3f} times, because only a random "
        "3,000 of 13,659 were kept. This holds for the LLM rows and for baselines read with --baselines; "
        "scores read with --b1 or --b2 are printed as supplied."
    )
    if not reweight_spark:
        footnote = "Spark reweighting is off. Every method is scored with the weights stored on its rows."
    sections.append(footnote)
    sections.append("")

    rows: list[ScoreRow] = list(baselines or [])
    payload: dict[str, object] = {}
    for path, mode, method, title in (
        (b4_path, "b4", "B4", "B4: LLM with the bug report and the patch"),
        (diff_only_path, "diff_only", "B5", "B5: LLM without retrieval"),
        (rag_path, "rag", "RAG", "RAG LLM"),
    ):
        if path is None:
            continue
        results = load_results(path)
        wrong = sorted({row.mode for row in results} - {mode})
        if wrong:
            raise ValueError(f"{path} holds mode {', '.join(wrong)}, expected {mode}")
        evaluation = evaluate(results, reweight_spark=reweight_spark)
        rows.extend(_score_rows(method, evaluation))
        payload[mode] = asdict(evaluation)
        sections.append(_method_section(title, evaluation))

    if not rows:
        raise ValueError("write_report needs at least one of rag, diff-only, b4, or baseline scores")

    caption = caption or "Reopen prediction at fix submission (t*)."
    comparison_md = markdown_comparison(rows, caption=caption)
    comparison_tex = latex_comparison(rows, caption=caption)
    sections.append("## Comparison")
    sections.append("")
    sections.append(comparison_md)
    text = "\n".join(sections).rstrip() + "\n"
    (out / "comparison.md").write_text(text, encoding="utf-8")
    (out / "comparison.tex").write_text(comparison_tex, encoding="utf-8")
    payload["comparison"] = [asdict(row) for row in ordered_rows(rows)]
    (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_baselines(output_dir: Path | str, *, reweight_spark: bool = True) -> list[ScoreRow]:
    """Test scores of B1-B3 from ``baseline_comparison/output`` (predictions and summaries)."""
    output_dir = Path(output_dir)
    rows: list[ScoreRow] = []
    for prefix, method in BASELINES.items():
        for project in PROJECTS:
            summary_path = output_dir / "summaries" / f"{prefix}_{project}.json"
            if not summary_path.exists():
                continue
            model = _best_on_validation(json.loads(summary_path.read_text(encoding="utf-8")))
            predictions = output_dir / "predictions" / f"{prefix}_{project}_{model}.csv"
            with predictions.open(encoding="utf-8", newline="") as handle:
                test = [row for row in csv.DictReader(handle) if row["split"] == "test"]
            truth = [int(row["y_true"]) for row in test]
            weight = SPARK_NEGATIVE_WEIGHT if project == "spark" and reweight_spark else 1.0
            block = classification_metrics(
                truth,
                [int(row["y_pred"]) for row in test],
                [1.0 if label else weight for label in truth],
            )
            rows.append(ScoreRow(method, project, block.precision, block.recall, block.f1, block.mcc))
    if not rows:
        raise ValueError(f"no baseline summaries under {output_dir}")
    return rows


def _best_on_validation(summary: dict) -> str:
    """The classifier with the best validation AUC; the first one if none has an AUC."""
    models = summary.get("models")
    if not models:
        return summary["model"]

    def val_auc(name: str) -> float:
        entry = models[name]
        auc = entry.get("val_auc")
        if auc is None:
            auc = ((entry.get("metrics") or {}).get("val") or {}).get("auc_roc")
        return -1.0 if auc is None else auc

    return max(models, key=val_auc)


def load_tagra_results(directory: Path | str, method: str = "B1") -> list[ScoreRow]:
    """The model with the best validation AUC from each ``*_temporal.json`` of a Tagra results directory."""
    directory = Path(directory)
    rows: list[ScoreRow] = []
    for path in sorted(directory.glob("*_temporal.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        project = data.get("project") or path.name.split("_", 1)[0]
        if not data.get("models"):
            continue
        best = data["models"][_best_on_validation(data)]["test"]
        rows.append(
            ScoreRow(
                method=method,
                project=str(project),
                precision=float(best["precision"]),
                recall=float(best["recall"]),
                f1=float(best["f1"]),
                mcc=float(best["mcc"]),
            )
        )
    return rows


def load_score_file(path: Path | str, method: str = "B2") -> list[ScoreRow]:
    """Load per-project precision/recall/f1/mcc.

    Accepts ``{"spark": {"precision": ..., "recall": ..., "f1": ..., "mcc": ...}}``,
    the same object nested under ``projects``, or a list of those objects with a
    ``project`` field.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("projects"), dict):
        data = data["projects"]
    rows: list[ScoreRow] = []
    if isinstance(data, dict):
        items = data.items()
    elif isinstance(data, list):
        items = [(item["project"], item) for item in data]
    else:
        raise ValueError(f"{path} is not a per-project score file")
    for project, scores in items:
        if not isinstance(scores, dict):
            continue
        rows.append(
            ScoreRow(
                method=str(scores.get("method", method)),
                project=str(project),
                precision=float(scores["precision"]),
                recall=float(scores["recall"]),
                f1=float(scores["f1"]),
                mcc=float(scores["mcc"]),
            )
        )
    return rows


def _score_rows(method: str, evaluation: Evaluation) -> list[ScoreRow]:
    return [
        ScoreRow(
            method=method,
            project=project,
            precision=block.precision,
            recall=block.recall,
            f1=block.f1,
            mcc=block.mcc,
        )
        for project, block in evaluation.by_project.items()
    ]


def _method_section(title: str, evaluation: Evaluation) -> str:
    lines = [f"## {title}", "", f"Overall: {_fmt_block(evaluation.overall)}", ""]
    if evaluation.spark_reweighted is not None and evaluation.spark_unweighted is not None:
        lines.append(f"- Spark reweighted: {_fmt_block(evaluation.spark_reweighted)}")
        lines.append(f"- Spark unweighted: {_fmt_block(evaluation.spark_unweighted)}")
        lines.append("")
    lines.append(_named_blocks("Fix type", evaluation.by_fix_type))
    lines.append("")
    lines.append(_named_blocks("Patch truncation", evaluation.by_truncation))
    lines.append("")
    lines.append(f"### evidence_status = insufficient\n\n{_fmt_block(evaluation.insufficient)}")
    lines.append("")
    diag = evaluation.diagnostics
    lines.append("### Validator diagnostics")
    lines.append("")
    lines.append(
        f"- Hallucinated citation rate: {diag.hallucinated_citation_rate:.3f} "
        f"({diag.n_hallucinated}/{diag.n_citations})"
    )
    lines.append(
        f"- Schema retry rate: {diag.schema_retry_rate:.3f} ({diag.n_schema_retries}/{diag.n})"
    )
    lines.append(
        f"- Decision-rule override rate: {diag.rule_override_rate:.3f} "
        f"({diag.n_overrides}/{diag.n})"
    )
    lines.append("")
    return "\n".join(lines)


def _named_blocks(title: str, blocks: dict) -> str:
    lines = [f"### {title}", ""]
    if not blocks:
        lines.append("No instances.")
        return "\n".join(lines)
    for name, block in blocks.items():
        lines.append(f"- {name}: {_fmt_block(block)}")
    return "\n".join(lines)


def _fmt_block(block) -> str:
    return (
        f"P {block.precision:.3f}  R {block.recall:.3f}  "
        f"F1 {block.f1:.3f}  MCC {block.mcc:.3f}  "
        f"(labeled {block.n_labeled}/{block.n}, positives {block.n_positive})"
    )
