"""Stage 4: citation check and the deterministic reopen rule.

The model proposes findings and a label. This module ignores the label. A
finding counts toward ``rule_label`` only when every required citation is a
real evidence id, and a line range, when present, sits inside that id's span.

Decision rule
-------------
gaps
    A verified condition with ``addressed == "no"``, or with
    ``addressed == "partial"``, a non-empty ``unhandled_part``, and at least
    one valid H hunk. Every gap has a valid R or C source. A condition marked
    ``unclear`` is not a gap. ``addressed == "no"`` does not need a hunk: the
    failure is that no hunk handles the condition. A partial gap does, because
    both sides (the remaining condition, and the hunk that handled the rest)
    have to be cited.

breaks
    A verified unmodified impact that cites a valid S snippet and a valid H
    hunk, and whose ``covered_by_test`` is null or is not a verified H or S
    citation. A verified covering test outranks the suspected break.

defects
    A mistake in the patch's own lines that cites a valid H hunk and states
    both what is wrong and the failure it causes. Without a stated failure it
    is a suspicion and does not count.

``missing_tests`` never produce a reopen by themselves.

Hallucinated citations
----------------------
A citation is hallucinated when the id is not in ``valid_evidence``, the line
range is inverted or outside the id's span, or the field does not contain an
id at all. Any hallucinated citation on a condition (source or hunks) or on an
impact's snippet or changed_by drops that finding from the decision. A
hallucinated ``covered_by_test`` does not drop the finding; it means the
covering test is unverified, so the impact remains a break. Every citation
token is counted, including those on dropped findings.
"""
from __future__ import annotations

import re

from .schemas import (
    LLMVerdict,
    CitationRecord,
    ValidatedResult,
    normalize_evidence,
)

# [S5:40-52], S5:40-52, [R2], R2. The dash may be a hyphen, en dash, or em dash.
_CITATION = re.compile(
    r"\[?\b([RCHS])(\d+)(?::(\d+)\s*[-–—]\s*(\d+))?\]?",
    re.IGNORECASE,
)

_EMPTY = {"", "null", "none"}


def validate_verdict(
    verdict: LLMVerdict,
    valid_evidence: dict[str, tuple[int, int] | None],
) -> ValidatedResult:
    """Apply the citation check and the decision rule. Does not call a model."""
    evidence = normalize_evidence(dict(valid_evidence))
    citations: list[CitationRecord] = []
    gap_ids: list[str] = []
    break_ids: list[str] = []
    unverified: list[str] = []

    for index, condition in enumerate(verdict.conditions):
        found: list[CitationRecord] = []
        for raw in condition.source:
            found.extend(_citations(raw, f"conditions[{index}].source", evidence))
        for raw in condition.hunks:
            found.extend(_citations(raw, f"conditions[{index}].hunks", evidence))
        citations.extend(found)
        status, reason = _condition_status(condition.addressed, condition.unhandled_part, found)
        if status == "gap":
            gap_ids.append(condition.id)
        elif status == "unverified":
            unverified.append(f"condition {condition.id}: {reason}")

    for index, impact in enumerate(verdict.unmodified_impacts):
        found = []
        found.extend(_citations(impact.snippet, f"unmodified_impacts[{index}].snippet", evidence))
        found.extend(_citations(impact.changed_by, f"unmodified_impacts[{index}].changed_by", evidence))
        if impact.covered_by_test:
            found.extend(
                _citations(
                    impact.covered_by_test,
                    f"unmodified_impacts[{index}].covered_by_test",
                    evidence,
                )
            )
        citations.extend(found)
        status, reason = _impact_status(found)
        if status == "break":
            break_ids.append(f"impact[{index}] {impact.snippet}/{impact.changed_by}")
        elif status == "unverified":
            unverified.append(f"impact[{index}]: {reason}")

    defect_ids: list[str] = []
    for index, defect in enumerate(verdict.patch_defects):
        found = _citations(defect.hunk, f"patch_defects[{index}].hunk", evidence)
        citations.extend(found)
        bad = [item for item in found if not item.valid]
        if bad:
            shown = ", ".join(item.raw for item in bad)
            unverified.append(f"defect[{index}]: hallucinated citation ({shown})")
        elif not any(_kind(item) == "H" for item in found):
            unverified.append(f"defect[{index}]: missing a valid H hunk")
        elif defect.defect.strip().lower() in _EMPTY or defect.failure.strip().lower() in _EMPTY:
            unverified.append(f"defect[{index}]: no stated failure")
        else:
            defect_ids.append(f"defect[{index}] {defect.hunk}")

    n_hallucinated = sum(1 for item in citations if not item.valid)
    rule_label = "reopen" if gap_ids or break_ids or defect_ids else "no_reopen"
    return ValidatedResult(
        rule_label=rule_label,
        n_citations=len(citations),
        n_hallucinated=n_hallucinated,
        gap_ids=gap_ids,
        break_ids=break_ids,
        defect_ids=defect_ids,
        unverified=unverified,
        citations=citations,
    )


def _condition_status(addressed: str, unhandled_part: str, cites: list[CitationRecord]) -> tuple[str, str]:
    """Return (gap|ok|unverified, reason)."""
    bad = [item for item in cites if not item.valid]
    if bad:
        shown = ", ".join(item.raw for item in bad)
        return "unverified", f"hallucinated citation ({shown})"
    sources = [item for item in cites if item.field.endswith(".source") and _kind(item) in {"R", "C"}]
    hunks = [item for item in cites if item.field.endswith(".hunks") and _kind(item) == "H"]
    if addressed in {"yes", "unclear"}:
        return "ok", addressed
    if addressed == "no":
        if not sources:
            return "unverified", "missing R or C source"
        return "gap", "addressed no"
    if addressed == "partial":
        if not unhandled_part.strip():
            return "ok", "partial with empty unhandled_part"
        if not sources:
            return "unverified", "missing R or C source"
        if not hunks:
            return "unverified", "partial gap missing a valid H hunk"
        return "gap", "partial with unhandled part"
    return "unverified", f"unsupported addressed value {addressed!r}"


def _impact_status(cites: list[CitationRecord]) -> tuple[str, str]:
    """Return (break|ok|unverified, reason).

    Coverage citations are allowed to be unverified: that removes the covering
    test and leaves a break. Snippet and changed_by citations are required, so
    a hallucinated one drops the finding.
    """
    snippet = [item for item in cites if item.field.endswith(".snippet")]
    changed = [item for item in cites if item.field.endswith(".changed_by")]
    cover = [item for item in cites if item.field.endswith(".covered_by_test")]
    bad_required = [item for item in snippet + changed if not item.valid]
    if bad_required:
        shown = ", ".join(item.raw for item in bad_required)
        return "unverified", f"hallucinated citation ({shown})"
    if not any(_kind(item) == "S" for item in snippet):
        return "unverified", "missing a valid S snippet"
    if not any(_kind(item) == "H" for item in changed):
        return "unverified", "missing a valid H hunk"
    if any(item.valid and _kind(item) in {"H", "S"} for item in cover):
        return "ok", "covered by test"
    return "break", "no verified covering test"


def _kind(item: CitationRecord) -> str | None:
    if not item.valid or not item.evidence_id:
        return None
    return item.evidence_id[0]


def _citations(raw: str, field: str, evidence: dict[str, tuple[int, int] | None]) -> list[CitationRecord]:
    text = (raw or "").strip()
    if text.lower() in _EMPTY:
        return []
    matches = list(_CITATION.finditer(text))
    if not matches:
        return [
            CitationRecord(
                field=field,
                raw=text,
                valid=False,
                reason="malformed",
            )
        ]
    records: list[CitationRecord] = []
    for match in matches:
        evidence_id = f"{match.group(1).upper()}{int(match.group(2))}"
        if match.group(3) is None:
            span: tuple[int, int] | None = None
        else:
            start, end = int(match.group(3)), int(match.group(4))
            span = (start, end)
        records.append(_check(match.group(0), field, evidence_id, span, evidence))
    return records


def _check(
    raw: str,
    field: str,
    evidence_id: str,
    span: tuple[int, int] | None,
    evidence: dict[str, tuple[int, int] | None],
) -> CitationRecord:
    base = dict(field=field, raw=raw, evidence_id=evidence_id)
    if span is not None and span[0] > span[1]:
        return CitationRecord(**base, line_start=span[0], line_end=span[1], valid=False, reason="inverted_range")
    if evidence_id not in evidence:
        return CitationRecord(
            **base,
            line_start=None if span is None else span[0],
            line_end=None if span is None else span[1],
            valid=False,
            reason="unknown_id",
        )
    allowed = evidence[evidence_id]
    if span is None:
        return CitationRecord(**base, valid=True, reason="ok")
    if allowed is None or not (allowed[0] <= span[0] <= span[1] <= allowed[1]):
        return CitationRecord(
            **base,
            line_start=span[0],
            line_end=span[1],
            valid=False,
            reason="out_of_range",
        )
    return CitationRecord(**base, line_start=span[0], line_end=span[1], valid=True, reason="ok")
