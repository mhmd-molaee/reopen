"""Majority vote over repeated predictor runs (predictor.vote)."""
from predictor.vote import vote


class Row:
    def __init__(self, decision, tag=""):
        self.decision = decision
        self.tag = tag


def test_majority_wins_and_keeps_an_agreeing_row():
    runs = [{"a": Row("no_reopen", "r1")}, {"a": Row("reopen", "r2")}, {"a": Row("reopen", "r3")}]
    [(row, n_reopen, n)] = vote(runs)
    assert (row.decision, row.tag, n_reopen, n) == ("reopen", "r2", 2, 3)


def test_minority_reopen_is_dropped():
    runs = [{"a": Row("reopen", "r1")}, {"a": Row("no_reopen", "r2")}, {"a": Row("no_reopen", "r3")}]
    [(row, n_reopen, n)] = vote(runs)
    assert (row.decision, row.tag, n_reopen) == ("no_reopen", "r2", 1)


def test_tie_counts_as_reopen_and_missing_runs_are_skipped():
    runs = [{"a": Row("reopen"), "b": Row("no_reopen")}, {"a": Row("no_reopen")}, {}]
    out = {i: (row.decision, n) for i, (row, _, n) in zip("ab", vote(runs))}
    assert out == {"a": ("reopen", 2), "b": ("no_reopen", 1)}
