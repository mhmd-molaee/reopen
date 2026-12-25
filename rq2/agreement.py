"""Fleiss' kappa, a bootstrap interval, and the adjudicated accuracy rate."""
from __future__ import annotations

import math
import random
from collections import Counter

LABELS = ("correct", "partial", "incorrect", "unjudgeable")


def fleiss_kappa(table: list[list[int]]) -> float | None:
    """Fleiss' kappa for a cases-by-categories count table.

    Every case must have been rated by the same number of raters. Returns
    None when chance agreement is 1, which happens only if every rating
    falls in one category.
    """
    if not table:
        raise ValueError("no cases")
    n_raters = sum(table[0])
    if n_raters < 2:
        raise ValueError("Fleiss' kappa needs at least two ratings per case")
    if any(sum(row) != n_raters for row in table):
        raise ValueError("every case must have the same number of ratings")
    n_cases = len(table)
    n_cats = len(table[0])
    pair_agree = []
    for row in table:
        pair_agree.append(sum(count * (count - 1) for count in row) / (n_raters * (n_raters - 1)))
    observed = sum(pair_agree) / n_cases
    category_share = [
        sum(row[j] for row in table) / (n_cases * n_raters) for j in range(n_cats)
    ]
    chance = sum(share * share for share in category_share)
    if math.isclose(chance, 1.0):
        return None
    return (observed - chance) / (1.0 - chance)


def pairwise_agreement(table: list[list[int]]) -> float:
    """Mean, over cases, of the share of rater pairs that chose the same label."""
    if not table:
        raise ValueError("no cases")
    n_raters = sum(table[0])
    scores = []
    for row in table:
        scores.append(sum(count * (count - 1) for count in row) / (n_raters * (n_raters - 1)))
    return sum(scores) / len(scores)


def unanimous_rate(table: list[list[int]]) -> float:
    if not table:
        raise ValueError("no cases")
    n_raters = sum(table[0])
    return sum(1 for row in table if max(row) == n_raters) / len(table)


def bootstrap_kappa(
    table: list[list[int]],
    *,
    replicates: int = 5000,
    seed: int = 0,
) -> tuple[float | None, float | None]:
    """Percentile interval for Fleiss' kappa, resampling cases."""
    if len(table) < 2:
        return None, None
    rng = random.Random(seed)
    values = []
    n = len(table)
    for _ in range(replicates):
        draw = [table[rng.randrange(n)] for _ in range(n)]
        kappa = fleiss_kappa(draw)
        if kappa is not None:
            values.append(kappa)
    if len(values) < replicates // 2:
        return None, None
    values.sort()
    lo = values[int(0.025 * (len(values) - 1))]
    hi = values[int(0.975 * (len(values) - 1))]
    return lo, hi


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must lie between 0 and n")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return centre - half, centre + half


def count_table(labels_by_case: dict[str, list[str]]) -> tuple[list[str], list[list[int]]]:
    """Turn case -> rater labels into the count table Fleiss' kappa expects."""
    case_ids = sorted(labels_by_case)
    table = []
    for case_id in case_ids:
        labels = labels_by_case[case_id]
        unknown = [label for label in labels if label not in LABELS]
        if unknown:
            raise ValueError(f"{case_id}: unknown label {unknown[0]!r}")
        counts = Counter(labels)
        table.append([counts[label] for label in LABELS])
    return case_ids, table


def accuracy(adjudicated: dict[str, str]) -> dict:
    """Strict and partial rates on adjudicated labels, excluding unjudgeable cases."""
    unknown = [label for label in adjudicated.values() if label not in LABELS]
    if unknown:
        raise ValueError(f"unknown adjudicated label {unknown[0]!r}")
    judgeable = {case: label for case, label in adjudicated.items() if label != "unjudgeable"}
    n = len(judgeable)
    n_correct = sum(label == "correct" for label in judgeable.values())
    n_partial = sum(label == "partial" for label in judgeable.values())
    n_incorrect = sum(label == "incorrect" for label in judgeable.values())
    interval = wilson_interval(n_correct, n) if n else None
    return {
        "n_cases": len(adjudicated),
        "n_unjudgeable": len(adjudicated) - n,
        "n_judgeable": n,
        "n_correct": n_correct,
        "n_partial": n_partial,
        "n_incorrect": n_incorrect,
        "strict_accuracy": (n_correct / n) if n else None,
        "strict_wilson_95": list(interval) if interval else None,
        "partial_rate": (n_partial / n) if n else None,
        "correct_or_partial_rate": ((n_correct + n_partial) / n) if n else None,
    }
