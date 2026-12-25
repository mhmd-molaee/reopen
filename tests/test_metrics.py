"""Weighted precision, recall, F1, and MCC, including the Spark correction."""
import math

import pytest
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

from evaluation.metrics import (
    classification_metrics,
    evaluate,
    negative_sample_weight,
)

from fakes import make_result


def test_spark_reweighted_precision_recall_f1_mcc_match_the_weighted_matrix():
    # One false negative and one false positive, negatives upweighted by 5.
    # TP=1, FN=1, FP=5, TN=10.
    y_true = [1, 1, 0, 0, 0]
    y_pred = [1, 0, 1, 0, 0]
    weights = [1, 1, 5, 5, 5]
    scored = classification_metrics(y_true, y_pred, weights)

    assert scored.tp == 1
    assert scored.fn == 1
    assert scored.fp == 5
    assert scored.tn == 10
    assert scored.precision == pytest.approx(1 / 6)
    assert scored.recall == pytest.approx(1 / 2)
    assert scored.f1 == pytest.approx(1 / 4)
    assert scored.mcc == pytest.approx(5 / math.sqrt(1980))
    assert scored.false_alarm_rate == pytest.approx(1 / 3)

    unweighted = classification_metrics(y_true, y_pred)
    assert unweighted.precision == pytest.approx(1 / 2)
    assert unweighted.recall == pytest.approx(1 / 2)
    assert unweighted.f1 == pytest.approx(1 / 2)
    assert unweighted.mcc == pytest.approx(1 / 6)
    assert unweighted.precision != pytest.approx(scored.precision)

    assert scored.precision == pytest.approx(precision_score(y_true, y_pred, sample_weight=weights))
    assert scored.recall == pytest.approx(recall_score(y_true, y_pred, sample_weight=weights))
    assert scored.f1 == pytest.approx(f1_score(y_true, y_pred, sample_weight=weights))
    assert scored.mcc == pytest.approx(matthews_corrcoef(y_true, y_pred, sample_weight=weights))


def test_prevalence_weight_is_exact_for_binary_fractions_and_restores_the_rate():
    # π_natural = 1/4, π_sample = 1/2 -> each negative stands for 3 natural negatives.
    assert negative_sample_weight(0.25, 0.5) == 3.0
    assert negative_sample_weight(0.0117, 0.0512) == ((1 - 0.0117) / 0.0117) / ((1 - 0.0512) / 0.0512)
    assert negative_sample_weight(0.0117, 0.0512) > 1

    rows = []
    for index in range(10):
        rows.append(
            make_result(
                instance_id=f"pos-{index}",
                project="spark",
                ground_truth=1,
                final_label="reopen",
                sample_weight=1.0,
            )
        )
    for index in range(10):
        rows.append(
            make_result(
                instance_id=f"neg-{index}",
                project="spark",
                ground_truth=0,
                final_label="no_reopen",
                sample_weight=1.0,
            )
        )
    scored = evaluate(rows, reweight_spark=True, natural_prevalence=0.25, sample_prevalence=0.5)
    weighted = scored.spark_reweighted
    assert weighted is not None and scored.spark_unweighted is not None
    assert weighted.tp == 10
    assert weighted.tn == 30
    assert weighted.fp == 0 and weighted.fn == 0
    total = weighted.tp + weighted.fp + weighted.fn + weighted.tn
    assert total == 40
    assert (weighted.tp + weighted.fn) / total == pytest.approx(0.25)
    assert scored.spark_unweighted.tn == 10
    assert (scored.spark_unweighted.tp + scored.spark_unweighted.fn) / 20 == pytest.approx(0.5)


def test_stored_spark_weights_are_not_applied_twice():
    rows = [
        make_result(instance_id="p", project="spark", ground_truth=1, final_label="reopen", sample_weight=1),
        make_result(instance_id="n", project="spark", ground_truth=0, final_label="reopen", sample_weight=5),
    ]
    scored = evaluate(rows, reweight_spark=True, natural_prevalence=0.25, sample_prevalence=0.5)
    # The negative is already weight 5, so the 0.25/0.5 correction (weight 3) must not replace it.
    assert scored.spark_reweighted is not None
    assert scored.spark_reweighted.fp == 5
    assert scored.spark_unweighted is not None
    assert scored.spark_unweighted.fp == 1


def test_stratification_and_validator_diagnostics():
    rows = [
        make_result(
            instance_id="a",
            project="spark",
            fix_type="pr",
            is_patch_truncated=True,
            ground_truth=1,
            final_label="no_reopen",
            evidence_status="insufficient",
            schema_retried=True,
            rule_overridden=False,
            n_citations=4,
            n_hallucinated=1,
        ),
        make_result(
            instance_id="b",
            project="hbase",
            fix_type="direct_push",
            is_patch_truncated=False,
            ground_truth=0,
            final_label="no_reopen",
            evidence_status="sufficient",
            schema_retried=False,
            rule_overridden=True,
            n_citations=0,
            n_hallucinated=0,
        ),
    ]
    scored = evaluate(rows)
    assert scored.by_project["spark"].fn == 1
    assert scored.by_project["hbase"].tn == 1
    assert scored.by_fix_type["pr"].fn == 1
    assert scored.by_fix_type["direct_push"].tn == 1
    assert scored.by_truncation["truncated"].n_labeled == 1
    assert scored.by_truncation["not_truncated"].tn == 1
    assert scored.insufficient.fn == 1
    assert scored.insufficient.n_labeled == 1
    assert scored.diagnostics.schema_retry_rate == pytest.approx(0.5)
    assert scored.diagnostics.rule_override_rate == pytest.approx(0.5)
    assert scored.diagnostics.hallucinated_citation_rate == pytest.approx(0.25)
    assert set(scored.by_project) == {"spark", "hbase"}


def test_decision_counts_an_unclear_condition_as_reopen():
    from fakes import condition, verdict
    clear = verdict(conditions=[condition(addressed="yes")], prediction="no_reopen")
    unclear = verdict(conditions=[condition(addressed="yes"), condition(id="c2", addressed="unclear")],
                      prediction="no_reopen")
    assert make_result(verdict=clear).decision == "no_reopen"
    assert make_result(verdict=unclear).decision == "reopen"
    assert make_result(final_label="reopen", verdict=clear).decision == "reopen"
    assert make_result(final_label="no_reopen").decision == "no_reopen"          # no verdict stored
    assert make_result(final_label=None, error="timeout").decision is None


def test_scores_use_the_decision():
    from fakes import condition, verdict
    from evaluation.metrics import evaluate
    unclear = verdict(conditions=[condition(addressed="unclear")], prediction="no_reopen")
    rows = [make_result(instance_id="a", ground_truth=1, verdict=unclear),
            make_result(instance_id="b", ground_truth=0)]
    ev = evaluate(rows)
    assert ev.overall.recall == 1.0 and ev.overall.precision == 1.0


def test_decision_counts_only_unclear_report_conditions_missing_code():
    from fakes import condition, verdict
    comment_only = verdict(conditions=[condition(addressed="yes"),
                                       condition(id="c2", source=["C3"], addressed="unclear")], prediction="no_reopen")
    report = verdict(conditions=[condition(source=["R2", "C1"], addressed="unclear")], prediction="no_reopen",
                     evidence_status="insufficient", missing_evidence="the callee", missing_evidence_kind="code")
    runtime = verdict(conditions=[condition(addressed="unclear")], prediction="no_reopen",
                      evidence_status="insufficient", missing_evidence="a screenshot", missing_evidence_kind="Runtime")
    assert make_result(verdict=comment_only).decision == "no_reopen"
    assert make_result(verdict=report).decision == "reopen"
    assert runtime.missing_evidence_kind == "runtime"
    assert make_result(verdict=runtime).decision == "no_reopen"
    assert make_result(final_label="reopen", verdict=runtime).decision == "reopen"


def test_decision_ignores_a_lone_patch_defect():
    from fakes import condition, verdict
    v = verdict(conditions=[condition(addressed="yes")], prediction="reopen")
    assert make_result(final_label="reopen", verdict=v, defect_ids=["d0"]).decision == "no_reopen"
    assert make_result(final_label="reopen", verdict=v, break_ids=["i0"]).decision == "reopen"
    assert make_result(final_label="reopen", verdict=v, break_ids=["i0"], defect_ids=["d0"]).decision == "reopen"
    assert make_result(final_label="reopen", verdict=v, gap_ids=["c1"]).decision == "reopen"
    assert make_result(final_label="reopen", verdict=v).decision == "reopen"      # ids not stored
