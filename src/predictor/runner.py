"""Resumable Stage 3 + Stage 4 batch runner.

Reads a JSONL file (or a directory of JSON files) of ``PredictorInput``.
Writes one ``InstanceResult`` per line. An instance already present with a
``final_label`` and no error is skipped, so a stopped run continues on the
next launch. A trailing partial line, from a crash mid-write, is dropped
first and that instance is run again. RAG, diff-only (B5), and B4 need
separate output files: completion is keyed by ``instance_id`` alone.

Schema failures retry once, with the validator's message appended to the
prompt. If the model's prediction disagrees with the Stage 4 rule, one
follow-up call asks it to resolve the disagreement. A second disagreement
keeps the rule label and sets ``rule_overridden``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .llm_client import LLMClientError, LLMResponse
from .prompts import disagreement_prompt, evidence_for_mode, messages_for, retry_user_prompt
from .schemas import InstanceResult, Label, Mode, PredictorInput, VerdictParseError, parse_verdict
from .validator import validate_verdict

log = logging.getLogger(__name__)


class PredictorModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        instance_id: str | None = None,
    ) -> LLMResponse: ...


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    model: str = ""


@dataclass
class RunStats:
    completed: int = 0
    skipped: int = 0
    failed: int = 0
    schema_retries: int = 0
    disagreements: int = 0
    overrides: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    output_path: str = ""
    results: list[InstanceResult] = field(default_factory=list)


def load_inputs(path: Path | str) -> list[PredictorInput]:
    """Load Section 2's export: a ``.jsonl`` file, or a directory of ``.json`` files."""
    path = Path(path)
    if path.is_dir():
        files = sorted(item for item in path.glob("*.json") if item.is_file())
        loaded: list[PredictorInput] = []
        for file in files:
            try:
                loaded.append(PredictorInput.model_validate_json(file.read_text(encoding="utf-8")))
            except Exception as exc:
                raise ValueError(f"{file}: {exc}") from exc
        return loaded
    loaded = []
    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            loaded.append(PredictorInput.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return loaded


def repair_trailing_partial(path: Path) -> None:
    """Drop a final line that was not finished with a newline."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    head, sep, _partial = data.rpartition(b"\n")
    path.write_bytes(head + b"\n" if sep else b"")


def completed_ids(path: Path) -> set[str]:
    """Instance ids that already have a successful row in ``path``."""
    done: set[str] = set()
    if not path.exists():
        return done
    # Not splitlines(): it also splits on U+2028 and U+0085, which JSON may hold unescaped.
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("instance_id") and record.get("final_label") and not record.get("error"):
            done.add(record["instance_id"])
    return done


def append_result(path: Path, result: InstanceResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = result.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def predict_one(instance: PredictorInput, client: PredictorModel) -> InstanceResult:
    """Run Stage 3 and Stage 4 for one instance. Network and schema errors are rows, not raises."""
    started = time.perf_counter()
    usage = _Usage()
    messages = messages_for(instance)
    schema_retried = False
    try:
        verdict, raw, schema_retried = _generate(client, messages, instance.instance_id, usage)
    except VerdictParseError as exc:
        return _failure(
            instance,
            str(exc),
            started,
            usage,
            schema_retried=True,
        )
    except LLMClientError as exc:
        return _failure(instance, str(exc), started, usage, schema_retried=False)

    evidence = evidence_for_mode(instance)
    validated = validate_verdict(verdict, evidence)
    disagreement_retried = False
    rule_overridden = False
    final: Label = verdict.prediction

    if verdict.prediction != validated.rule_label:
        disagreement_retried = True
        followup = [
            *messages,
            {"role": "assistant", "content": raw},
            {"role": "user", "content": disagreement_prompt(verdict, validated)},
        ]
        try:
            revised, _raw2, retried_again = _generate(client, followup, instance.instance_id, usage)
        except VerdictParseError as exc:
            schema_retried = True
            rule_overridden = True
            final = validated.rule_label
            log.info(
                "%s disagreement follow-up failed schema validation (%s); keeping rule label %s",
                instance.instance_id,
                exc,
                final,
            )
        except LLMClientError as exc:
            return _failure(
                instance,
                str(exc),
                started,
                usage,
                schema_retried=schema_retried,
                disagreement_retried=True,
            )
        else:
            schema_retried = schema_retried or retried_again
            verdict = revised
            validated = validate_verdict(verdict, evidence)
            if verdict.prediction != validated.rule_label:
                rule_overridden = True
                final = validated.rule_label
            else:
                final = verdict.prediction

    result = _success(
        instance,
        verdict,
        validated_label=validated.rule_label,
        final_label=final,
        rule_overridden=rule_overridden,
        schema_retried=schema_retried,
        disagreement_retried=disagreement_retried,
        n_citations=validated.n_citations,
        n_hallucinated=validated.n_hallucinated,
        gap_ids=validated.gap_ids,
        break_ids=validated.break_ids,
        defect_ids=validated.defect_ids,
        unverified=validated.unverified,
        started=started,
        usage=usage,
    )
    log.info(
        "%s label=%s rule=%s overridden=%s schema_retry=%s disagreement=%s "
        "citations=%d hallucinated=%d tokens=%d+%d latency=%.2fs",
        instance.instance_id,
        result.final_label,
        result.rule_label,
        result.rule_overridden,
        result.schema_retried,
        result.disagreement_retried,
        result.n_citations,
        result.n_hallucinated,
        result.prompt_tokens,
        result.completion_tokens,
        result.latency_s,
    )
    return result


def run_batch(
    inputs: Path | str | list[PredictorInput],
    output_path: Path | str,
    client: PredictorModel,
    *,
    force_mode: Mode | None = None,
    limit: int | None = None,
) -> RunStats:
    """Predict every unfinished instance and append it to ``output_path``."""
    output = Path(output_path)
    pending, skipped = _pending(inputs, output, force_mode, limit)
    produced: list[InstanceResult] = []
    for instance in pending:
        try:
            result = predict_one(instance, client)
        except AssertionError:
            raise
        except Exception as exc:
            log.exception("instance %s failed", instance.instance_id)
            result = _failure(instance, f"{type(exc).__name__}: {exc}", time.perf_counter(), _Usage())
        append_result(output, result)
        produced.append(result)
    return _summarize(produced, skipped, output)


async def run_batch_async(
    inputs: Path | str | list[PredictorInput],
    output_path: Path | str,
    client: PredictorModel,
    *,
    force_mode: Mode | None = None,
    limit: int | None = None,
    concurrency: int = 4,
) -> RunStats:
    """Same as ``run_batch``, with a cap on how many instances run at once."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    output = Path(output_path)
    pending, skipped = _pending(inputs, output, force_mode, limit)
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    produced: list[InstanceResult] = []

    async def _one(instance: PredictorInput) -> InstanceResult:
        async with semaphore:
            try:
                result = await asyncio.to_thread(predict_one, instance, client)
            except AssertionError:
                raise
            except Exception as exc:
                log.exception("instance %s failed", instance.instance_id)
                result = _failure(instance, f"{type(exc).__name__}: {exc}", time.perf_counter(), _Usage())
        async with write_lock:
            append_result(output, result)
            produced.append(result)
        return result

    await asyncio.gather(*(_one(instance) for instance in pending))
    return _summarize(produced, skipped, output)


def _pending(
    inputs: Path | str | list[PredictorInput],
    output: Path,
    force_mode: Mode | None,
    limit: int | None,
) -> tuple[list[PredictorInput], int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    repair_trailing_partial(output)
    done = completed_ids(output)
    if isinstance(inputs, list):
        loaded = inputs
    else:
        loaded = load_inputs(inputs)
    pending: list[PredictorInput] = []
    skipped = 0
    seen: set[str] = set()
    for instance in loaded:
        if force_mode is not None and instance.mode != force_mode:
            instance = instance.model_copy(update={"mode": force_mode})
        if instance.instance_id in done or instance.instance_id in seen:
            skipped += 1
            continue
        seen.add(instance.instance_id)
        pending.append(instance)
        if limit is not None and len(pending) >= limit:
            break
    return pending, skipped


def _generate(
    client: PredictorModel,
    messages: list[dict[str, str]],
    instance_id: str,
    usage: _Usage,
) -> tuple[object, str, bool]:
    """Return ``(verdict, raw_text, schema_retried)``. Raise ``VerdictParseError`` after one retry."""
    first = _call(client, messages, instance_id, usage)
    try:
        return parse_verdict(first.content), first.content, False
    except VerdictParseError as exc:
        retried = [dict(message) for message in messages]
        if retried[-1]["role"] != "user":
            raise VerdictParseError("schema retry expects the prompt to end in a user message") from exc
        retried[-1]["content"] = retry_user_prompt(retried[-1]["content"], str(exc))
        second = _call(client, retried, instance_id, usage)
        try:
            return parse_verdict(second.content), second.content, True
        except VerdictParseError as again:
            raise VerdictParseError(str(again)) from again


def _call(
    client: PredictorModel,
    messages: list[dict[str, str]],
    instance_id: str,
    usage: _Usage,
) -> LLMResponse:
    response = client.complete(messages, instance_id=instance_id)
    usage.prompt_tokens += response.prompt_tokens
    usage.completion_tokens += response.completion_tokens
    usage.calls += 1
    usage.model = response.model or usage.model
    return response


def _success(
    instance: PredictorInput,
    verdict,
    *,
    validated_label: Label,
    final_label: Label,
    rule_overridden: bool,
    schema_retried: bool,
    disagreement_retried: bool,
    n_citations: int,
    n_hallucinated: int,
    gap_ids: list[str],
    break_ids: list[str],
    defect_ids: list[str],
    unverified: list[str],
    started: float,
    usage: _Usage,
) -> InstanceResult:
    return InstanceResult(
        instance_id=instance.instance_id,
        project=instance.project,
        mode=instance.mode,
        fix_type=instance.fix_type,
        ground_truth=instance.ground_truth,
        sample_weight=instance.sample_weight,
        is_patch_truncated=instance.is_patch_truncated,
        final_label=final_label,
        rule_label=validated_label,
        rule_overridden=rule_overridden,
        schema_retried=schema_retried,
        disagreement_retried=disagreement_retried,
        n_calls=usage.calls,
        n_citations=n_citations,
        n_hallucinated=n_hallucinated,
        gap_ids=gap_ids,
        break_ids=break_ids,
        defect_ids=defect_ids,
        unverified=unverified,
        evidence_status=verdict.evidence_status,
        failure_category=verdict.failure_category,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_s=time.perf_counter() - started,
        model=usage.model,
        verdict=verdict,
        error=None,
    )


def _failure(
    instance: PredictorInput,
    message: str,
    started: float,
    usage: _Usage,
    *,
    schema_retried: bool = False,
    disagreement_retried: bool = False,
) -> InstanceResult:
    return InstanceResult(
        instance_id=instance.instance_id,
        project=instance.project,
        mode=instance.mode,
        fix_type=instance.fix_type,
        ground_truth=instance.ground_truth,
        sample_weight=instance.sample_weight,
        is_patch_truncated=instance.is_patch_truncated,
        schema_retried=schema_retried,
        disagreement_retried=disagreement_retried,
        n_calls=usage.calls,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_s=max(0.0, time.perf_counter() - started),
        model=usage.model,
        error=message[:4000],
    )


def _summarize(produced: list[InstanceResult], skipped: int, output: Path) -> RunStats:
    return RunStats(
        completed=sum(1 for row in produced if row.succeeded),
        skipped=skipped,
        failed=sum(1 for row in produced if not row.succeeded),
        schema_retries=sum(1 for row in produced if row.schema_retried),
        disagreements=sum(1 for row in produced if row.disagreement_retried),
        overrides=sum(1 for row in produced if row.rule_overridden),
        prompt_tokens=sum(row.prompt_tokens for row in produced),
        completion_tokens=sum(row.completion_tokens for row in produced),
        output_path=str(output),
        results=produced,
    )
