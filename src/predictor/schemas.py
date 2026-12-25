"""Contracts between Section 2, the Stage 3 LLM, and the Stage 4 validator.

``PredictorInput`` is the only thing this package reads from the retrieval
pipeline. ``LLMVerdict`` is what the model must return. ``InstanceResult`` is
what the runner writes, one JSON object per line, and what evaluation reads.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ProjectName = Literal["spark", "hbase", "hadoop", "cassandra", "vscode"]
Mode = Literal["rag", "diff_only", "b4"]
FixType = Literal["pr", "direct_push"]
Addressed = Literal["yes", "partial", "no", "unclear"]
EvidenceStatus = Literal["sufficient", "insufficient"]
FailureCategory = Literal[
    "incomplete_fix",
    "caller_breakage",
    "regression",
    "untested_edge_case",
    "non_code",
    "none",
]
Label = Literal["reopen", "no_reopen"]

PROJECTS: tuple[ProjectName, ...] = ("spark", "hbase", "hadoop", "cassandra", "vscode")

PROJECT_DISPLAY: dict[str, str] = {
    "spark": "Apache Spark",
    "hbase": "Apache HBase",
    "hadoop": "Apache Hadoop",
    "cassandra": "Apache Cassandra",
    "vscode": "VS Code",
}

# Evidence ids in the prompt: R report, C comment, H hunk, S repository snippet.
_EVIDENCE_ID = re.compile(r"^([RCHS])(\d+)$", re.IGNORECASE)

# Spark's never-reopened issues are capped (see reopen_data.config), which lifts
# the sample prevalence from the natural rate to about 5.12%. Evaluation uses
# these when a Spark run has not already stamped ``sample_weight``.
SPARK_NATURAL_PREVALENCE = 0.0117
SPARK_SAMPLE_PREVALENCE = 0.0512

# 3,000 of the 13,659 never-reopened Spark issues were kept, so each stands for
# 4.553. The same number as SPARK_NEG_WEIGHT in baseline_comparison/metrics.py,
# so that the LLM rows and the baseline rows of a table are weighted alike.
SPARK_NEGATIVE_WEIGHT = 13_659 / 3_000


def canonical_evidence_id(value: str) -> str:
    match = _EVIDENCE_ID.fullmatch(value.strip())
    if not match:
        raise ValueError(
            f"evidence id {value!r} is not of the form R1, C1, H1, or S1"
        )
    return f"{match.group(1).upper()}{int(match.group(2))}"


def normalize_evidence(raw: dict[str, Any]) -> dict[str, tuple[int, int] | None]:
    """Coerce a Section 2 evidence map into id -> inclusive line span or None.

    ``None`` means the evidence is prose (a report paragraph or a comment) and
    has no legal line range. A citation that adds ``:start-end`` to such an id
    is out of range.
    """
    if not isinstance(raw, dict):
        raise ValueError("valid_evidence must be an object of id -> [start, end] or null")
    out: dict[str, tuple[int, int] | None] = {}
    for key, span in raw.items():
        evidence_id = canonical_evidence_id(str(key))
        if span is None:
            out[evidence_id] = None
            continue
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError(f"{evidence_id} span must be [start, end] or null, got {span!r}")
        start, end = span
        if isinstance(start, bool) or isinstance(end, bool):
            raise ValueError(f"{evidence_id} line numbers must be integers")
        try:
            start_i, end_i = int(start), int(end)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{evidence_id} line numbers must be integers") from exc
        if start_i < 0 or end_i < start_i:
            raise ValueError(f"{evidence_id} has an illegal line span {(start_i, end_i)}")
        out[evidence_id] = (start_i, end_i)
    return out


def _norm_token(value: Any, *, allowed: set[str], field: str) -> Any:
    if not isinstance(value, str):
        return value
    token = value.strip().lower().replace("-", "_").replace(" ", "_")
    if token in allowed:
        return token
    return value


class Condition(BaseModel):
    """One requirement extracted from the report or a comment before t*."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    source: list[str]
    addressed: Addressed
    hunks: list[str]
    unhandled_part: str
    # Asked for in one pilot run only (Dec 19 2026, `merge5`); not used by the decision rule.
    central: bool | None = None

    @field_validator("addressed", mode="before")
    @classmethod
    def _addressed(cls, value: Any) -> Any:
        return _norm_token(value, allowed={"yes", "partial", "no", "unclear"}, field="addressed")


class UnmodifiedImpact(BaseModel):
    """An unmodified region whose assumption a hunk may break."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    snippet: str
    changed_by: str
    assumption: str = ""
    problem: str = ""
    covered_by_test: str | None

    @field_validator("covered_by_test", mode="before")
    @classmethod
    def _null_coverage(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
            return None
        return value


class PatchDefect(BaseModel):
    """A mistake in the lines the patch itself adds or changes."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    hunk: str
    defect: str = ""
    failure: str = ""


class LLMVerdict(BaseModel):
    """Structured Stage 3 output. Extra keys (including scores) are rejected."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    conditions: list[Condition]
    unmodified_impacts: list[UnmodifiedImpact]
    patch_defects: list[PatchDefect] = Field(default_factory=list)
    missing_tests: list[str]
    conflicts: list[str]
    evidence_status: EvidenceStatus
    missing_evidence: str = ""
    # "code": what is missing is code or diff that exists in the repository; "runtime": only running
    # the program or a tool would show it. "" when evidence is sufficient, and in runs before Dec 19 2026.
    missing_evidence_kind: Literal["", "code", "runtime"] = ""
    failure_category: FailureCategory
    prediction: Label
    explanation: str = Field(min_length=1)
    recommended_fix: str = ""

    @field_validator("evidence_status", mode="before")
    @classmethod
    def _status(cls, value: Any) -> Any:
        return _norm_token(value, allowed={"sufficient", "insufficient"}, field="evidence_status")

    @field_validator("missing_evidence_kind", mode="before")
    @classmethod
    def _missing_kind(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return ""
        return _norm_token(value, allowed={"code", "runtime"}, field="missing_evidence_kind")

    @field_validator("failure_category", mode="before")
    @classmethod
    def _category(cls, value: Any) -> Any:
        return _norm_token(
            value,
            allowed={
                "incomplete_fix",
                "caller_breakage",
                "regression",
                "untested_edge_case",
                "non_code",
                "none",
            },
            field="failure_category",
        )

    @field_validator("prediction", mode="before")
    @classmethod
    def _prediction(cls, value: Any) -> Any:
        return _norm_token(value, allowed={"reopen", "no_reopen"}, field="prediction")

    @model_validator(mode="after")
    def _cross_fields(self) -> LLMVerdict:
        if self.prediction == "no_reopen" and self.recommended_fix.strip():
            raise ValueError("recommended_fix must be empty when prediction is no_reopen")
        if self.evidence_status == "insufficient" and not self.missing_evidence.strip():
            raise ValueError(
                "missing_evidence must name what is missing when evidence_status is insufficient"
            )
        return self


class PredictorInput(BaseModel):
    """One instance at t*, as Section 2 will export it.

    ``user_prompt`` is the material (bug report, comments before t*, patch, and
    in RAG mode the repository context). This package wraps it with the Stage 3
    instructions. ``valid_evidence`` lists every evidence id that appears in
    that material, mapped to an inclusive line span or to null when the item
    has no lines. Mode ``b4`` is bug report plus patch: the runner drops the
    discussion and the repository context, and drops their ``C`` and ``S`` ids,
    before the model and the validator see the instance.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    instance_id: str = Field(min_length=1)
    project: ProjectName
    language: str = Field(min_length=1)
    mode: Mode
    fix_type: FixType
    ground_truth: Literal[0, 1] | None = None
    sample_weight: float = Field(default=1.0, gt=0)
    is_patch_truncated: bool = False
    user_prompt: str = Field(min_length=1)
    valid_evidence: dict[str, tuple[int, int] | None]

    @field_validator("project", "mode", "fix_type", mode="before")
    @classmethod
    def _lower_literals(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("valid_evidence", mode="before")
    @classmethod
    def _evidence(cls, value: Any) -> Any:
        return normalize_evidence(value)

    @field_validator("ground_truth", mode="before")
    @classmethod
    def _label(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        if value is True:
            return 1
        if value is False:
            return 0
        return value


class CitationRecord(BaseModel):
    """One citation token checked against ``valid_evidence``."""

    model_config = ConfigDict(extra="forbid")

    field: str
    raw: str
    evidence_id: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    valid: bool
    reason: str


class ValidatedResult(BaseModel):
    """Stage 4 decision for one verdict.

    ``rule_label`` is reopen only when at least one verified gap, verified
    break, or verified defect remains. The model's own ``prediction`` is not consulted here; the
    runner compares the two and may ask the model to resolve a disagreement.
    """

    model_config = ConfigDict(extra="forbid")

    rule_label: Label
    n_citations: int = Field(ge=0)
    n_hallucinated: int = Field(ge=0)
    gap_ids: list[str]
    break_ids: list[str]
    defect_ids: list[str] = Field(default_factory=list)
    unverified: list[str]
    citations: list[CitationRecord]

    @property
    def hallucinated_rate(self) -> float:
        if self.n_citations == 0:
            return 0.0
        return self.n_hallucinated / self.n_citations


class InstanceResult(BaseModel):
    """One finished (or failed) runner row. Evaluation reads these JSONL files."""

    model_config = ConfigDict(extra="ignore")

    instance_id: str
    project: ProjectName
    mode: Mode
    fix_type: FixType
    ground_truth: Literal[0, 1] | None = None
    sample_weight: float = Field(default=1.0, gt=0)
    is_patch_truncated: bool = False
    final_label: Label | None = None
    rule_label: Label | None = None
    rule_overridden: bool = False
    schema_retried: bool = False
    disagreement_retried: bool = False
    n_calls: int = 0
    n_citations: int = 0
    n_hallucinated: int = 0
    gap_ids: list[str] = Field(default_factory=list)
    break_ids: list[str] = Field(default_factory=list)
    defect_ids: list[str] = Field(default_factory=list)
    unverified: list[str] = Field(default_factory=list)
    evidence_status: EvidenceStatus | None = None
    failure_category: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    verdict: LLMVerdict | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.final_label is not None and not self.error

    @property
    def decision(self) -> Label | None:
        """The label the system reports (decisions of Dec 19 2026: recall matters more than false
        alarms, and a fix nobody can verify is one a maintainer should check before closing the bug).

        "reopen" when the validated findings include a gap (a condition of the bug the patch leaves
        unhandled) or a break (unmodified code the patch breaks, the case retrieval is there for); or
        when a condition taken from the bug report (it cites an [R#] id) is "unclear" and what is
        missing is code (missing_evidence_kind is not "runtime"). A defect in the patch's own lines
        counts only together with a gap or a break. On the validation pilots, a lone defect was right
        no more often than chance (5 of 48 flags over five runs), and so were unclear conditions raised
        only in comments or settled only by a run; counting unclear report conditions caught 2-3 times
        as many reopened bugs as final_label alone.
        Results without the finding ids (an error, or a run before the ids were stored) fall back to
        final_label."""
        if self.final_label is None:
            return None
        if self.gap_ids or self.break_ids:
            return "reopen"
        if self.final_label == "reopen" and not self.defect_ids:
            return "reopen"     # findings not recorded: keep the final label
        v = self.verdict
        if v is None or v.missing_evidence_kind == "runtime":
            return "no_reopen"
        from_report = lambda c: any(s.strip("[]").upper().startswith("R") for s in c.source)
        if any(c.addressed == "unclear" and from_report(c) for c in v.conditions):
            return "reopen"
        return "no_reopen"


def verdict_example() -> dict[str, Any]:
    """A schema-valid skeleton embedded in the user prompt."""
    return {
        "conditions": [],
        "unmodified_impacts": [],
        "patch_defects": [],
        "missing_tests": [],
        "conflicts": [],
        "evidence_status": "sufficient",
        "missing_evidence": "",
        "missing_evidence_kind": "",
        "failure_category": "none",
        "prediction": "no_reopen",
        "explanation": "Replace this with 3 to 6 sentences for the developer, each claim cited.",
        "recommended_fix": "",
    }


def verdict_schema_text() -> str:
    """Compact schema shown to the model. Kept in lockstep with ``LLMVerdict``."""
    example = json.dumps(verdict_example(), indent=2)
    return f"""{example}

Field rules:
- conditions[] : {{id, condition, source, addressed, hunks, unhandled_part}}
  source is a list of report or comment ids (R1, C1). hunks is a list of hunk ids (H1).
  addressed is one of: yes, partial, no, unclear.
  unhandled_part is "" unless addressed is partial.
- unmodified_impacts[] : {{snippet, changed_by, assumption, problem, covered_by_test}}
  snippet is an S id. changed_by is an H id.
  covered_by_test is an H or S id of a test with a meaningful assertion, or null.
- patch_defects[] : {{hunk, defect, failure}}
  hunk is an H id with the faulty lines (H2:40-44). defect says what is wrong in them.
  failure says when it shows and what goes wrong: the compile or syntax error, the exception or
  wrong result and the input that causes it, or the test or check that fails.
- missing_tests : list of strings. These never flip the label to reopen by themselves.
- conflicts : list of strings describing disagreements between sources.
- evidence_status : sufficient or insufficient.
- missing_evidence : "" when evidence_status is sufficient; otherwise name the missing material.
- missing_evidence_kind : "" when evidence_status is sufficient. Otherwise "code" when the missing material
  is code or diff that exists in the repository at that commit, or "runtime" when only running the program
  or a tool would show it: a reproduction, screenshots, logs or tool output, timing, or how an external
  library, browser, terminal, or operating system behaves.
- failure_category : incomplete_fix, caller_breakage, regression, untested_edge_case, non_code, or none.
- prediction : reopen or no_reopen.
- explanation : 3 to 6 sentences, with bracketed citations.
- recommended_fix : "" when prediction is no_reopen; otherwise a concrete change.
Do not add fields. Do not output a probability or a score."""


class VerdictParseError(ValueError):
    """The model text was not a JSON object that validates as ``LLMVerdict``."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response.

    Models sometimes wrap the object in a ```json fence or a sentence. String
    contents are respected, so braces inside strings do not end the object.
    """
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```\s*$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as first_error:
        start = stripped.find("{")
        if start < 0:
            raise VerdictParseError(str(first_error)) from first_error
        try:
            value = json.loads(_balanced_object(stripped, start))
        except json.JSONDecodeError as exc:
            raise VerdictParseError(str(exc)) from exc
        except ValueError as exc:
            raise VerdictParseError(str(exc)) from exc
    if not isinstance(value, dict):
        raise VerdictParseError("model JSON was not an object")
    return value


def parse_verdict(text: str) -> LLMVerdict:
    """Parse and validate a Stage 3 response. The error text is safe to show the model."""
    data = extract_json_object(text)
    try:
        return LLMVerdict.model_validate(data)
    except Exception as exc:
        # Pydantic's ValidationError string is the schema-retry appendix.
        from pydantic import ValidationError

        if isinstance(exc, ValidationError):
            raise VerdictParseError(str(exc)) from exc
        raise


def _balanced_object(text: str, start: int) -> str:
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise ValueError("unterminated JSON object")
