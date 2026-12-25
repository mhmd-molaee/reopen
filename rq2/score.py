"""Read the rating files and write the RQ2 agreement report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .agreement import (
    LABELS,
    accuracy,
    bootstrap_kappa,
    count_table,
    fleiss_kappa,
    pairwise_agreement,
    unanimous_rate,
)


def read_ratings(path: Path) -> dict[str, str]:
    labels = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "case_id" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError(f"{path}: expected columns case_id, label, note")
        for row in reader:
            case_id = (row.get("case_id") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not case_id:
                continue
            if not label:
                raise ValueError(f"{path}: {case_id} has no label")
            if label not in LABELS:
                raise ValueError(f"{path}: {case_id} has label {label!r}")
            if case_id in labels:
                raise ValueError(f"{path}: {case_id} is rated twice")
            labels[case_id] = label
    return labels


def rater_name(path: Path) -> str:
    stem = path.stem
    if stem.startswith("ratings_"):
        stem = stem[len("ratings_"):]
    return stem


def load_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.exists():
        raise ValueError(f"{path}: sample manifest is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def load_rating_dir(directory: Path) -> dict[str, dict[str, str]]:
    manifest = load_manifest(directory)
    ratings = {}
    for rater in manifest["raters"]:
        path = directory / f"ratings_{rater}.csv"
        if not path.exists():
            raise ValueError(f"{path}: missing rating sheet")
        ratings[rater] = read_ratings(path)
    return ratings


def score(
    ratings: dict[str, dict[str, str]],
    manifest: dict,
    adjudicated: dict[str, str] | None = None,
) -> dict:
    raters = list(manifest["raters"])
    if set(ratings) != set(raters):
        raise ValueError("rating sheets must match the raters in the manifest")
    overlap = list(manifest["overlap"])
    unique = {rater: list(manifest["unique"][rater]) for rater in raters}
    expected = {rater: set(overlap) | set(unique[rater]) for rater in raters}
    for rater in raters:
        got = set(ratings[rater])
        if got != expected[rater]:
            raise ValueError(f"{rater}: rated cases do not match the assignment")
    labels_by_case = {
        case_id: [ratings[rater][case_id] for rater in raters]
        for case_id in overlap
    }
    _, table = count_table(labels_by_case)
    kappa = fleiss_kappa(table)
    lo, hi = bootstrap_kappa(table)
    report = {
        "raters": raters,
        "n_raters": len(raters),
        "n_overlap": len(overlap),
        "n_unique": sum(len(unique[rater]) for rater in raters),
        "n_cases": len(overlap) + sum(len(unique[rater]) for rater in raters),
        "labels": list(LABELS),
        "fleiss_kappa": kappa,
        "fleiss_kappa_bootstrap_95": [lo, hi],
        "pairwise_agreement": pairwise_agreement(table),
        "unanimous_rate": unanimous_rate(table),
        "label_counts": {
            label: sum(row[index] for row in table) for index, label in enumerate(LABELS)
        },
        "cases_with_any_unjudgeable": sum(
            1 for labels in labels_by_case.values() if "unjudgeable" in labels
        ),
    }
    if adjudicated is not None:
        missing = set(overlap) - set(adjudicated)
        extra = set(adjudicated) - set(overlap)
        if missing or extra:
            raise ValueError("adjudicated.csv must contain exactly the shared cases")
        final = dict(adjudicated)
        for rater in raters:
            for case_id in unique[rater]:
                final[case_id] = ratings[rater][case_id]
        report["accuracy"] = accuracy(final)
        report["accuracy"]["n_shared_adjudicated"] = len(adjudicated)
        report["accuracy"]["n_single_rated"] = report["n_unique"]
    return report


def write_report(report: dict, path: Path) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def format_report(report: dict) -> str:
    kappa = report["fleiss_kappa"]
    lo, hi = report["fleiss_kappa_bootstrap_95"]
    lines = [
        f"Raters: {', '.join(report['raters'])}",
        f"Shared cases: {report['n_overlap']}",
        f"Single-rated cases: {report['n_unique']}",
        f"Pairwise agreement on the shared cases: {report['pairwise_agreement']:.3f}",
        f"Unanimous shared cases: {report['unanimous_rate']:.3f}",
    ]
    if kappa is None:
        lines.append("Fleiss' kappa: undefined (every rating is in one category)")
    else:
        interval = ""
        if lo is not None and hi is not None:
            interval = f" (bootstrap 95% {lo:.3f} to {hi:.3f})"
        lines.append(f"Fleiss' kappa on the shared cases: {kappa:.3f}{interval}")
    lines.append(
        "Shared cases with at least one unjudgeable rating: "
        f"{report['cases_with_any_unjudgeable']}"
    )
    accuracy_block = report.get("accuracy")
    if accuracy_block:
        rate = accuracy_block["strict_accuracy"]
        interval = accuracy_block["strict_wilson_95"]
        lines.append(
            f"Correct: {accuracy_block['n_correct']} / {accuracy_block['n_judgeable']} judgeable"
            f" ({accuracy_block['n_unjudgeable']} unjudgeable)"
        )
        if rate is not None and interval is not None:
            lines.append(
                f"Strict accuracy: {rate:.3f} (Wilson 95% {interval[0]:.3f} to {interval[1]:.3f})"
            )
        lines.append(
            "Shared cases use the adjudicated label. "
            f"The other {accuracy_block['n_single_rated']} cases use the one rater who labelled them."
        )
        lines.append(f"Partial: {accuracy_block['n_partial']} / {accuracy_block['n_judgeable']}")
    else:
        lines.append("Accuracy is not scored until adjudicated.csv holds the shared cases.")
    return "\n".join(lines)
