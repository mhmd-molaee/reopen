"""Precision, recall, F1, and MCC for reopen prediction.

Spark's never-reopened issues are capped, so a sample drawn from the processed
data has about a 5.12% reopen rate against a natural rate of about 1.17%.
Positives keep weight 1. Each sampled negative is multiplied by the ratio of
the natural negative-to-positive odds to the sample odds, which puts the
weighted prevalence back at the natural rate. ``sample_weight`` on each result
row is that multiplier. When the rows are still all weight 1, pass
``reweight_spark=True`` and ``SPARK_NEGATIVE_WEIGHT`` (13,659 / 3,000) is applied.

Metrics use the weighted confusion matrix:

    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)
    MCC       = (TP*TN - FP*FN) / sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN))

A denominator of zero yields 0. Counts are sums of sample weights, so an
integer weight is the same as repeating the row that many times.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from predictor.schemas import (
    PROJECTS,
    SPARK_NEGATIVE_WEIGHT,
    InstanceResult,
)


@dataclass(frozen=True)
class Confusion:
    tp: float
    fp: float
    fn: float
    tn: float


@dataclass(frozen=True)
class MetricBlock:
    precision: float
    recall: float
    f1: float
    mcc: float
    false_alarm_rate: float
    tp: float
    fp: float
    fn: float
    tn: float
    n: int
    n_labeled: int
    n_positive: int


@dataclass(frozen=True)
class Diagnostics:
    """Validator and runner rates. The denominator of each rate is ``n`` rows,
    except the hallucination rate, which is pooled citations (0 when none)."""

    n: int
    n_labeled: int
    n_failed: int
    n_citations: int
    n_hallucinated: int
    hallucinated_citation_rate: float
    n_schema_retries: int
    schema_retry_rate: float
    n_overrides: int
    rule_override_rate: float


@dataclass(frozen=True)
class Evaluation:
    overall: MetricBlock
    by_project: dict[str, MetricBlock]
    by_fix_type: dict[str, MetricBlock]
    by_truncation: dict[str, MetricBlock]
    insufficient: MetricBlock
    diagnostics: Diagnostics
    spark_reweighted: MetricBlock | None
    spark_unweighted: MetricBlock | None


def negative_sample_weight(natural_prevalence: float, sample_prevalence: float) -> float:
    """Weight for each kept negative so the weighted prevalence equals ``natural_prevalence``.

    ``w = ((1 - π_natural) / π_natural) / ((1 - π_sample) / π_sample)``.
    Undersampling negatives (π_sample > π_natural) produces a weight above 1.
    """
    if not 0.0 < natural_prevalence < 1.0 or not 0.0 < sample_prevalence < 1.0:
        raise ValueError("prevalences must lie in (0, 1)")
    natural_odds = (1.0 - natural_prevalence) / natural_prevalence
    sample_odds = (1.0 - sample_prevalence) / sample_prevalence
    return natural_odds / sample_odds


def as_binary(value: object) -> int:
    if value in (1, True, "reopen", "1"):
        return 1
    if value in (0, False, "no_reopen", "0"):
        return 0
    raise ValueError(f"not a binary reopen label: {value!r}")


def confusion_counts(
    y_true: list[object],
    y_pred: list[object],
    sample_weight: list[float] | None = None,
) -> Confusion:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    if sample_weight is None:
        weights = [1.0] * len(y_true)
    else:
        if len(sample_weight) != len(y_true):
            raise ValueError("sample_weight differs in length from y_true")
        weights = [float(weight) for weight in sample_weight]
    tp = fp = fn = tn = 0.0
    for truth, pred, weight in zip(y_true, y_pred, weights):
        if weight < 0:
            raise ValueError("sample_weight must be non-negative")
        actual = as_binary(truth)
        guessed = as_binary(pred)
        if actual == 1 and guessed == 1:
            tp += weight
        elif actual == 0 and guessed == 1:
            fp += weight
        elif actual == 1 and guessed == 0:
            fn += weight
        else:
            tn += weight
    return Confusion(tp, fp, fn, tn)


def metrics_from_counts(counts: Confusion, *, n: int, n_labeled: int, n_positive: int) -> MetricBlock:
    precision = counts.tp / (counts.tp + counts.fp) if counts.tp + counts.fp else 0.0
    recall = counts.tp / (counts.tp + counts.fn) if counts.tp + counts.fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    denom = (
        (counts.tp + counts.fp)
        * (counts.tp + counts.fn)
        * (counts.tn + counts.fp)
        * (counts.tn + counts.fn)
    )
    mcc = ((counts.tp * counts.tn - counts.fp * counts.fn) / math.sqrt(denom)) if denom > 0 else 0.0
    false_alarm = counts.fp / (counts.fp + counts.tn) if counts.fp + counts.tn else 0.0
    return MetricBlock(
        precision=precision,
        recall=recall,
        f1=f1,
        mcc=mcc,
        false_alarm_rate=false_alarm,
        tp=counts.tp,
        fp=counts.fp,
        fn=counts.fn,
        tn=counts.tn,
        n=n,
        n_labeled=n_labeled,
        n_positive=n_positive,
    )


def classification_metrics(
    y_true: list[object],
    y_pred: list[object],
    sample_weight: list[float] | None = None,
) -> MetricBlock:
    """P / R / F1 / MCC for parallel label lists. This is the function the unit tests lock."""
    counts = confusion_counts(y_true, y_pred, sample_weight)
    n_positive = sum(1 for value in y_true if as_binary(value) == 1)
    return metrics_from_counts(counts, n=len(y_true), n_labeled=len(y_true), n_positive=n_positive)


def load_results(path: Path | str) -> list[InstanceResult]:
    """Load a runner JSONL, keeping the latest successful row per instance.

    A later failure does not erase an earlier success. Two successes keep the
    later one.
    """
    path = Path(path)
    chosen: dict[str, InstanceResult] = {}
    order: list[str] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = InstanceResult.model_validate_json(line)
        if row.instance_id not in chosen:
            order.append(row.instance_id)
            chosen[row.instance_id] = row
            continue
        chosen[row.instance_id] = _prefer(chosen[row.instance_id], row)
    return [chosen[key] for key in order]


def evaluate(
    results: list[InstanceResult],
    *,
    reweight_spark: bool = False,
    natural_prevalence: float | None = None,
    sample_prevalence: float | None = None,
) -> Evaluation:
    """Score ``results``. Labels come from ``InstanceResult.decision``: ``final_label`` (the rule label
    after an override), or "reopen" when a condition is unclear.

    With ``reweight_spark``, Spark negatives whose weight is still 1 receive
    ``SPARK_NEGATIVE_WEIGHT``. If any Spark negative already has another
    weight, the stored weights are kept so a Section 2 export is not corrected
    twice. Other projects are unchanged. ``spark_unweighted`` is always the
    Spark slice at weight 1, so the sampling effect can be read off beside the
    corrected numbers.
    """
    rows = _latest(results)
    if reweight_spark:
        effective = apply_spark_reweight(
            rows,
            natural_prevalence=natural_prevalence,
            sample_prevalence=sample_prevalence,
        )
    else:
        effective = [row.model_copy() for row in rows]

    by_project: dict[str, MetricBlock] = {}
    for project in _project_order(effective):
        by_project[project] = _block([row for row in effective if row.project == project])

    by_fix: dict[str, MetricBlock] = {}
    for fix_type in ("pr", "direct_push"):
        group = [row for row in effective if row.fix_type == fix_type]
        if group:
            by_fix[fix_type] = _block(group)

    by_truncation: dict[str, MetricBlock] = {}
    truncated = [row for row in effective if row.is_patch_truncated]
    intact = [row for row in effective if not row.is_patch_truncated]
    if truncated:
        by_truncation["truncated"] = _block(truncated)
    if intact:
        by_truncation["not_truncated"] = _block(intact)

    spark_rows = [row for row in effective if row.project == "spark"]
    spark_reweighted = _block(spark_rows) if spark_rows else None
    spark_unweighted = (
        _block([row.model_copy(update={"sample_weight": 1.0}) for row in spark_rows]) if spark_rows else None
    )
    return Evaluation(
        overall=_block(effective),
        by_project=by_project,
        by_fix_type=by_fix,
        by_truncation=by_truncation,
        insufficient=_block([row for row in effective if row.evidence_status == "insufficient"]),
        diagnostics=_diagnostics(rows),
        spark_reweighted=spark_reweighted,
        spark_unweighted=spark_unweighted,
    )


def apply_spark_reweight(
    rows: list[InstanceResult],
    *,
    natural_prevalence: float | None = None,
    sample_prevalence: float | None = None,
) -> list[InstanceResult]:
    """Return a copy with Spark negative weights set, unless they are already set.

    The weight is ``SPARK_NEGATIVE_WEIGHT`` unless both prevalences are given.
    """
    spark_negatives = [row for row in rows if row.project == "spark" and row.ground_truth == 0]
    if not spark_negatives or any(row.sample_weight != 1.0 for row in spark_negatives):
        return [row.model_copy() for row in rows]
    weight = SPARK_NEGATIVE_WEIGHT
    if natural_prevalence is not None and sample_prevalence is not None:
        weight = negative_sample_weight(natural_prevalence, sample_prevalence)
    adjusted: list[InstanceResult] = []
    for row in rows:
        if row.project == "spark" and row.ground_truth == 0:
            adjusted.append(row.model_copy(update={"sample_weight": weight}))
        elif row.project == "spark" and row.ground_truth == 1:
            adjusted.append(row.model_copy(update={"sample_weight": 1.0}))
        else:
            adjusted.append(row.model_copy())
    return adjusted


def _block(rows: list[InstanceResult]) -> MetricBlock:
    labeled = [row for row in rows if row.ground_truth is not None and row.final_label is not None and not row.error]
    if not labeled:
        return metrics_from_counts(Confusion(0, 0, 0, 0), n=len(rows), n_labeled=0, n_positive=0)
    counts = confusion_counts(
        [row.ground_truth for row in labeled],
        [1 if row.decision == "reopen" else 0 for row in labeled],
        [row.sample_weight for row in labeled],
    )
    n_positive = sum(1 for row in labeled if row.ground_truth == 1)
    return metrics_from_counts(counts, n=len(rows), n_labeled=len(labeled), n_positive=n_positive)


def _diagnostics(rows: list[InstanceResult]) -> Diagnostics:
    n = len(rows)
    n_citations = sum(row.n_citations for row in rows)
    n_hallucinated = sum(row.n_hallucinated for row in rows)
    n_schema = sum(1 for row in rows if row.schema_retried)
    n_overrides = sum(1 for row in rows if row.rule_overridden)
    return Diagnostics(
        n=n,
        n_labeled=sum(1 for row in rows if row.succeeded and row.ground_truth is not None),
        n_failed=sum(1 for row in rows if not row.succeeded),
        n_citations=n_citations,
        n_hallucinated=n_hallucinated,
        hallucinated_citation_rate=(n_hallucinated / n_citations) if n_citations else 0.0,
        n_schema_retries=n_schema,
        schema_retry_rate=(n_schema / n) if n else 0.0,
        n_overrides=n_overrides,
        rule_override_rate=(n_overrides / n) if n else 0.0,
    )


def _latest(results: list[InstanceResult]) -> list[InstanceResult]:
    chosen: dict[str, InstanceResult] = {}
    order: list[str] = []
    for row in results:
        if row.instance_id not in chosen:
            order.append(row.instance_id)
            chosen[row.instance_id] = row
            continue
        chosen[row.instance_id] = _prefer(chosen[row.instance_id], row)
    return [chosen[key] for key in order]


def _prefer(old: InstanceResult, new: InstanceResult) -> InstanceResult:
    if new.succeeded and not old.succeeded:
        return new
    if old.succeeded and not new.succeeded:
        return old
    return new


def _project_order(rows: list[InstanceResult]) -> list[str]:
    present = {row.project for row in rows}

    def key(name: str) -> tuple[int, str]:
        try:
            return (PROJECTS.index(name), name)  # type: ignore[arg-type]
        except ValueError:
            return (len(PROJECTS), name)

    return sorted(present, key=key)
