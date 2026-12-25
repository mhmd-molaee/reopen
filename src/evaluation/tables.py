"""Markdown and LaTeX booktabs tables for the baselines B1-B5 and RAG (our system).

B4 is the LLM with the bug report and the patch only. B5 adds the discussion:
it is the predictor's ``diff_only`` mode, which leaves out the retrieved code.

Rows are per project. A macro-average row is the unweighted mean of the
per-project cells for that method (each project counts once). The F1 pivot is
the compact comparison; the long table carries precision, recall, F1, and MCC.
"""
from __future__ import annotations

from dataclasses import dataclass

from predictor.schemas import PROJECT_DISPLAY, PROJECTS

_METHOD_RANK = {name: rank for rank, name in enumerate(
    ("B1", "B1 (no text)", "B2", "B3", "B3 (other classifiers)", "B4", "B5", "RAG"))}


@dataclass(frozen=True)
class ScoreRow:
    method: str
    project: str
    precision: float
    recall: float
    f1: float
    mcc: float


def macro_average(rows: list[ScoreRow]) -> list[ScoreRow]:
    """Unweighted mean of each metric across projects, per method."""
    groups: dict[str, list[ScoreRow]] = {}
    for row in rows:
        if row.project == "macro":
            continue
        groups.setdefault(row.method, []).append(row)
    averaged: list[ScoreRow] = []
    for method, group in groups.items():
        n = len(group)
        averaged.append(
            ScoreRow(
                method=method,
                project="macro",
                precision=sum(row.precision for row in group) / n,
                recall=sum(row.recall for row in group) / n,
                f1=sum(row.f1 for row in group) / n,
                mcc=sum(row.mcc for row in group) / n,
            )
        )
    return averaged


def ordered_rows(rows: list[ScoreRow]) -> list[ScoreRow]:
    """Project order, then method order, with one macro row per method at the end."""
    body = [row for row in rows if row.project != "macro"]
    projects = sorted(body, key=lambda row: (_project_key(row.project), _method_key(row.method)))
    macros = sorted(macro_average(body), key=lambda row: _method_key(row.method))
    return projects + macros


def markdown_comparison(
    rows: list[ScoreRow],
    *,
    caption: str = "Reopen prediction at fix submission (t*).",
) -> str:
    """Long metrics table plus an F1 pivot, as Markdown."""
    ordered = ordered_rows(rows)
    long = _markdown_table(
        ["Method", "Project", "Precision", "Recall", "F1", "MCC"],
        [
            [
                row.method,
                _project_name(row.project),
                _fmt(row.precision),
                _fmt(row.recall),
                _fmt(row.f1),
                _fmt(row.mcc),
            ]
            for row in ordered
        ],
        numeric_from=2,
    )
    pivot = _markdown_pivot(ordered)
    return f"{caption}\n\n{long}\n\nF1 by project\n\n{pivot}\n"


def latex_comparison(
    rows: list[ScoreRow],
    *,
    caption: str = "Reopen prediction at fix submission (t*).",
    label: str = "tab:reopen-metrics",
) -> str:
    """Two booktabs tables. The fragment expects ``\\usepackage{booktabs}``."""
    ordered = ordered_rows(rows)
    methods = _methods(ordered)
    long_body = []
    macro_started = False
    for row in ordered:
        if row.project == "macro" and not macro_started:
            long_body.append(r"\midrule")
            macro_started = True
        long_body.append(
            " & ".join(
                [
                    latex_escape(row.method),
                    latex_escape(_project_name(row.project)),
                    _fmt(row.precision),
                    _fmt(row.recall),
                    _fmt(row.f1),
                    _fmt(row.mcc),
                ]
            )
            + r" \\"
        )
    long = _latex_table(
        caption=caption,
        label=label,
        column_spec="llrrrr",
        header=r"Method & Project & Precision & Recall & F1 & MCC \\",
        body="\n".join(long_body),
    )
    pivot_header = " & ".join(["Project", *[latex_escape(method) for method in methods]]) + r" \\"
    pivot_lines = []
    projects = _pivot_projects(ordered)
    macro_started = False
    for project in projects:
        if project == "macro" and not macro_started:
            pivot_lines.append(r"\midrule")
            macro_started = True
        cells = [latex_escape(_project_name(project))]
        for method in methods:
            match = next((row for row in ordered if row.method == method and row.project == project), None)
            cells.append(_fmt(match.f1) if match else "---")
        pivot_lines.append(" & ".join(cells) + r" \\")
    pivot = _latex_table(
        caption=caption + " F1 by project.",
        label=label + "-f1",
        column_spec="l" + "c" * len(methods),
        header=pivot_header,
        body="\n".join(pivot_lines),
    )
    return "% requires \\usepackage{booktabs}\n" + long + "\n" + pivot


def latex_escape(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(char, char) for char in text)


def _markdown_pivot(ordered: list[ScoreRow]) -> str:
    methods = _methods(ordered)
    projects = _pivot_projects(ordered)
    header = ["Project", *methods]
    body = []
    for project in projects:
        cells = [_project_name(project)]
        for method in methods:
            match = next((row for row in ordered if row.method == method and row.project == project), None)
            cells.append(_fmt(match.f1) if match else "---")
        body.append(cells)
    return _markdown_table(header, body, numeric_from=1)


def _markdown_table(header: list[str], body: list[list[str]], *, numeric_from: int) -> str:
    def cell(value: str) -> str:
        return value.replace("|", "\\|")

    head = "| " + " | ".join(cell(item) for item in header) + " |"
    align = []
    for index in range(len(header)):
        align.append("---:" if index >= numeric_from else "---")
    rule = "|" + "|".join(align) + "|"
    lines = [head, rule]
    for row in body:
        lines.append("| " + " | ".join(cell(item) for item in row) + " |")
    return "\n".join(lines)


def _latex_table(*, caption: str, label: str, column_spec: str, header: str, body: str) -> str:
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{" + latex_escape(caption) + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{" + column_spec + "}",
            r"\toprule",
            header,
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _methods(rows: list[ScoreRow]) -> list[str]:
    found = {row.method for row in rows}
    return sorted(found, key=_method_key)


def _pivot_projects(rows: list[ScoreRow]) -> list[str]:
    found = {row.project for row in rows}
    return sorted(found, key=_project_key)


def _method_key(name: str) -> tuple[int, str]:
    return (_METHOD_RANK.get(name, 100), name)


def _project_key(name: str) -> tuple[int, str]:
    if name == "macro":
        return (len(PROJECTS) + 1, name)
    try:
        return (PROJECTS.index(name), name)  # type: ignore[arg-type]
    except ValueError:
        return (len(PROJECTS), name)


def _project_name(name: str) -> str:
    if name == "macro":
        return "Macro average"
    return PROJECT_DISPLAY.get(name, name)
