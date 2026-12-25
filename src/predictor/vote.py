"""Majority vote over repeated runs of the predictor.

    python -m predictor vote run1.jsonl run2.jsonl run3.jsonl --out voted.jsonl

GPT-6 Luna takes no temperature 0, so two runs on the same input differ; on the validation pilots
single runs of one prompt differed by up to 0.08 MCC. The vote takes each instance's
``InstanceResult.decision`` in every run and keeps the majority (ties: "reopen", since recall
matters more than false alarms). The voted row is the first run whose decision agrees with the
majority, so its explanation supports the label; ``vote`` records the count.
"""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import InstanceResult


def load(path: str | Path) -> dict[str, InstanceResult]:
    """Successful rows of one run by instance id (a later row replaces an earlier one)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = InstanceResult.model_validate_json(line)
            if row.succeeded:
                out[row.instance_id] = row
    return out


def vote(runs: list[dict[str, InstanceResult]]) -> list[tuple[InstanceResult, int, int]]:
    """(row, runs voting reopen, runs answering) per instance answered by at least one run."""
    ids = list(dict.fromkeys(i for run in runs for i in run))
    out = []
    for i in ids:
        rows = [run[i] for run in runs if i in run]
        n_reopen = sum(r.decision == "reopen" for r in rows)
        label = "reopen" if 2 * n_reopen >= len(rows) else "no_reopen"
        out.append((next(r for r in rows if r.decision == label), n_reopen, len(rows)))
    return out


def write(voted: list[tuple[InstanceResult, int, int]], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row, n_reopen, n in voted:
            data = json.loads(row.model_dump_json())
            data["vote"] = {"reopen": n_reopen, "runs": n}
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
