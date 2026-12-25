"""Stage 3 prompts: system prompt, user prompt, schema retry, and disagreement.

The same seven steps run for ``rag``, ``diff_only`` (B5: full context without
retrieval), and ``b4`` (bug report plus patch). Diff-only drops the
``## Repository context`` section and replaces step 3 so the model cannot
treat absent callers as evidence. B4 also drops the discussion section, so
the patch text stays the one already fitted in the shared budget.
"""
from __future__ import annotations

import re

from .schemas import (
    PROJECT_DISPLAY,
    LLMVerdict,
    PredictorInput,
    ValidatedResult,
    verdict_schema_text,
)

_REPO_SECTION = re.compile(
    r"^## Repository context\b.*?(?=^## |\Z)",
    re.MULTILINE | re.DOTALL,
)
# Section 2 may title the discussion either way. Both are the comments-before-t* segment.
_DISCUSSION_SECTION = re.compile(
    r"^## (?:Comments before \S|Issue discussion\b).*?(?=^## |\Z)",
    re.MULTILINE | re.DOTALL,
)

# Evidence kinds shown in each mode: R report, C comment, H hunk, S repository snippet.
_EVIDENCE_KINDS = {"rag": "RCHS", "diff_only": "RCH", "b4": "RH"}

_STEP1 = """\
Step 1. Conditions. From the bug report and the comments posted before t* (the issue discussion and the review of the pull request), list every distinct condition the fix has to satisfy. Give each an id (c1, c2, ...). Cite each source as [R#] or [C#]. A reviewer's request is a condition only if it is about the bug; the patch shown is the merged one, so check whether it already does what was asked. Leave out requests that are not about the program's behavior, such as release notes, backports or cherry-picks to other branches, documentation in other places, and follow-up work agreed for later, unless the bug report itself is about them. Approvals, "LGTM", "+1", a reviewer or the author saying they tested it, and a passing CI report do not show that the fix is complete: reviewers judge the lines in front of them and often miss untouched callers and other cases of the bug. Decide every condition from the code yourself."""

_STEP1_B4 = """\
Step 1. Conditions. This run has no issue discussion. From the bug report only, list every distinct condition the fix has to satisfy. Give each an id (c1, c2, ...). Cite each source as [R#]. Do not cite a [C#] id, and do not infer comments that are not in the material."""

_STEP3_RAG = """\
Step 3. Unmodified code. Using the repository context, list every unmodified snippet whose assumption is broken by a hunk. Cite the snippet as [S#] and the hunk as [H#]. State the assumption the snippet makes and the problem the change causes. An unmodified test that the change makes fail is such a snippet too. If a test hunk or snippet asserts the behavior with a meaningful assertion, put that id in covered_by_test. Otherwise set covered_by_test to null. Do not invent callers that are not in the material."""

_STEP3_NO_REPO = """\
Step 3. Unmodified code. This run has no repository context. Do not infer callers, callees, or other files you cannot see. There are no [S#] ids in this run, so return an empty unmodified_impacts list. Do not treat the absence of repository context as a break."""

_STEP4_DEFECTS = """\
Step 4. The patch's own lines. Read every added or changed line for a mistake that will surface after the merge: code or scripts that do not parse or compile, an exception or a wrong result on an input that occurs in normal use, an existing test or static check that will fail, or a build, script, or configuration setting that does not do what it is meant to do. Put each one in patch_defects with the hunk lines, what is wrong, and the failure it causes. List only a mistake you can show from the lines in the material. Style, naming, wording of messages, comments or documentation, missing documentation, missing tests, contrived inputs, and behavior that depends on code you cannot see are not defects. A CI report before the merge shows what the build and the tests did: if it shows them passing, do not claim that the patch fails to compile or breaks a test run by that CI; if it shows a failing check, look for the lines that cause it."""

_STEP4 = """\
Step 5. Tests and conflicts. List missing tests: scenarios the patch should have asserted and did not. List conflicts between sources. When two sources disagree, apply the precedence rules: code outranks prose, later comments before t* outrank earlier report text, and a covering test with a meaningful assertion outranks a suspected break."""

_STEP4_B4 = """\
Step 5. Tests and conflicts. List missing tests: scenarios the patch should have asserted and did not. List conflicts between the bug report and the patch. Code outranks prose, and a covering test with a meaningful assertion outranks a suspected break. This run has no discussion, so no comment can outrank the report."""


def system_prompt(project: str, language: str) -> str:
    """Senior-reviewer system prompt for one project and language."""
    name = PROJECT_DISPLAY.get(project, project)
    return f"""You are a senior code reviewer for {name} ({language}).
You are looking at a bug fix at the moment it was accepted (t*): the patch as it was merged, after code review. Decide whether the bug will be reopened, and explain the decision to the developer and to the maintainer who is about to close the bug. Return one JSON object and nothing else. No markdown fences. No probabilities. No scores.

Rules:
1. Use ONLY the provided material. Cite every claim with a bracketed evidence id, for example [R2], [C1], [H3], [S5:40-52]. A line range must fall inside the lines of that evidence item.
2. A gap or a break counts ONLY if it is cited on both sides: the condition or dependency, and the failing hunk. A defect in the patch's own lines counts ONLY if it cites those lines and states the concrete failure. An uncited suspicion is written in the explanation as "unverified" and does not support a reopen.
3. Precedence: code outranks prose. A later comment made before t* outranks earlier bug-report text. A covering test with a meaningful assertion outranks a suspected break.
4. If evidence needed to decide a condition or a break is missing, set evidence_status to "insufficient", name what is missing, mark the affected conditions "unclear", and do not guess.

Decision rule for prediction:
- A gap is a condition with addressed "no", or addressed "partial" with a non-empty unhandled_part and at least one cited hunk. Every gap cites a report or comment id ([R#] or [C#]). A gap must leave the reported failure, or another failure that a user or a test would notice, in place; an imperfection in wording, logging, documentation, or style is not a gap.
- A break is an unmodified impact that cites both a snippet ([S#]) and the hunk that changes it ([H#]), and whose covered_by_test is null.
- A defect is an entry of patch_defects that cites the faulty hunk ([H#]) and states the failure it causes.
- prediction is "reopen" if there is at least one gap, at least one break, or at least one defect. Otherwise prediction is "no_reopen".
- missing_tests alone never yields "reopen". A condition marked "unclear" is not a gap.
- recommended_fix is an empty string when prediction is "no_reopen".
- explanation is 3 to 6 sentences for the developer, with citations."""


def strip_repository_context(material: str) -> str:
    """Remove the repository-context section from Section 2 material."""
    return _drop_section(material, _REPO_SECTION)


def strip_discussion(material: str) -> str:
    """Remove the comments-before-t* section, leaving the bug report and the patch."""
    return _drop_section(material, _DISCUSSION_SECTION)


def evidence_for_mode(instance: PredictorInput) -> dict[str, tuple[int, int] | None]:
    """Evidence ids still present after this mode's strips.

    An id whose section was removed is not a citation the model can make: B4
    has no comments or repository snippets, and diff-only (B5) has no
    snippets. Those ids are dropped before Stage 4, which makes a citation of
    them hallucinated.
    """
    kept = _EVIDENCE_KINDS[instance.mode]
    return {
        evidence_id: span
        for evidence_id, span in instance.valid_evidence.items()
        if evidence_id[:1] in kept
    }


def _drop_section(material: str, pattern: re.Pattern[str]) -> str:
    stripped = pattern.sub("", material)
    return re.sub(r"\n{3,}", "\n\n", stripped).strip()


def render_user_prompt(instance: PredictorInput) -> str:
    """Render the Stage 3 user message for this instance's mode."""
    material = instance.user_prompt.strip()
    step1 = _STEP1
    step4 = _STEP4
    if instance.mode == "b4":
        material = strip_discussion(strip_repository_context(material))
        step1 = _STEP1_B4
        step3 = _STEP3_NO_REPO
        step4 = _STEP4_B4
    elif instance.mode == "diff_only":
        material = strip_repository_context(material)
        step3 = _STEP3_NO_REPO
    else:
        step3 = _STEP3_RAG
    truncation = ""
    if instance.is_patch_truncated:
        truncation = (
            "\nThe patch text is truncated. If a condition cannot be checked because the "
            "relevant hunk is missing from the material, mark that condition unclear and "
            "set evidence_status to insufficient. Do not guess how the missing lines behave.\n"
        )
    # The instance id holds the public issue key, so it stays out of the prompt.
    return f"""Project: {PROJECT_DISPLAY.get(instance.project, instance.project)}
Language: {instance.language}
Fix type: {instance.fix_type}
Mode: {instance.mode}
{truncation}
Follow these seven steps in order, then return the JSON object. Do not add fields and do not output a probability or a score.

{step1}

Step 2. Patch check. For each condition, set addressed to yes, partial, no, or unclear by reading the hunks. Cite the hunk ids you used. If the condition is only partly handled, set unhandled_part to the specific remaining case. Otherwise set unhandled_part to "".

{step3}

{_STEP4_DEFECTS}

{step4}

Step 6. Evidence check. If you cannot cite both sides of a suspected gap or break from the material, set evidence_status to "insufficient", name the missing evidence, say whether it is code in the repository or something only a run would show (missing_evidence_kind), and set the affected conditions to "unclear". Otherwise set evidence_status to "sufficient", missing_evidence to "" and missing_evidence_kind to "".

Step 7. Label. Apply the decision rule from the system prompt. Set failure_category to the best fitting value, or "none" when prediction is "no_reopen". Write the explanation (3 to 6 sentences, with citations) and the recommended fix.

## Material

{material}

## Output schema

{verdict_schema_text()}
"""


def retry_user_prompt(user_prompt: str, error: str) -> str:
    """Append the exact validation error for the one schema retry."""
    return (
        f"{user_prompt.rstrip()}\n\n"
        "The previous response was rejected by the schema validator. "
        "Return only a corrected JSON object.\n"
        f"Validation error:\n{error}"
    )


def disagreement_prompt(verdict: LLMVerdict, validated: ValidatedResult) -> str:
    """Ask the model to reconcile its prediction with the decision rule, once."""
    gaps = ", ".join(validated.gap_ids) if validated.gap_ids else "none"
    breaks = ", ".join(validated.break_ids) if validated.break_ids else "none"
    defects = ", ".join(validated.defect_ids) if validated.defect_ids else "none"
    excluded = "\n".join(f"- {item}" for item in validated.unverified) or "- none"
    return f"""Your prediction was "{verdict.prediction}", but the deterministic decision rule applied to your own cited findings returns "{validated.rule_label}".

Verified gaps (these count): {gaps}
Verified breaks (these count): {breaks}
Verified defects in the patch's own lines (these count): {defects}
Findings excluded because a citation was missing, hallucinated, or out of range:
{excluded}

The rule is: prediction is "reopen" only when at least one verified gap, verified break, or verified defect remains. missing_tests do not count. unclear conditions do not count. An impact whose covered_by_test cites a real test is not a break. A citation counts only when its id is present in the material, and a line range counts only when it falls inside that evidence.

Return one JSON object of the same schema. Either correct the prediction so it matches the rule, or revise the findings if a citation was wrong. Do not introduce an evidence id that was not in the material. Do not output a probability or a score."""


def messages_for(instance: PredictorInput) -> list[dict[str, str]]:
    """The initial system and user messages for one instance."""
    return [
        {"role": "system", "content": system_prompt(instance.project, instance.language)},
        {"role": "user", "content": render_user_prompt(instance)},
    ]
