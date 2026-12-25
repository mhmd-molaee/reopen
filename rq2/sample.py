"""Draw the RQ2 sample and write one packet per case."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from predictor.schemas import InstanceResult
from reopen_data.build import revert_exclusion
from reopen_data.config import PROCESSED_DIR, PROJECTS, ROOT

PROJECT_ORDER = ("spark", "hbase", "hadoop", "cassandra", "vscode")
DEFAULT_RESULTS = ROOT / "results" / "predictor" / "test"
DEFAULT_N = 36
OVERLAP_N = 12
UNIQUE_PER_RATER = 6
N_RATERS = 4
DEFAULT_SEED = 0
MIN_PER_PROJECT = 2
PLACEHOLDER_RATERS = ("person1", "person2", "person3", "person4")


def issue_key(instance_id: str) -> str:
    return instance_id.split("-", 1)[1]


def issue_url(project: str, key: str) -> str:
    spec = PROJECTS[project]
    if spec.tracker == "jira":
        return f"https://issues.apache.org/jira/browse/{key}"
    return f"https://github.com/{spec.github_repo}/issues/{key}"


def result_path(results_dir: Path, project: str) -> Path:
    return results_dir / f"{project}_test_rag_luna.jsonl"


def load_frame(results_dir: Path) -> tuple[list[dict], dict]:
    """Test cases that were labelled failed and that the system decided to flag."""
    frame = []
    summary = {}
    for project in PROJECT_ORDER:
        path = result_path(results_dir, project)
        if not path.exists():
            raise FileNotFoundError(path)
        rows = [
            InstanceResult.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        kept = []
        n_reopened = 0
        n_excluded = 0
        for row in rows:
            if row.ground_truth != 1 or row.error or row.verdict is None:
                continue
            n_reopened += 1
            key = issue_key(row.instance_id)
            if project == "spark" and revert_exclusion(key):
                n_excluded += 1
                continue
            if row.decision != "reopen":
                continue
            kept.append({
                "instance_id": row.instance_id,
                "project": project,
                "key": key,
                "url": issue_url(project, key),
                "fix_type": row.fix_type,
                "explanation": row.verdict.explanation,
                "recommended_fix": row.verdict.recommended_fix,
            })
        frame.extend(kept)
        summary[project] = {
            "reopened_in_result_file": n_reopened,
            "excluded_spark_reverts": n_excluded,
            "flagged_and_failed": len(kept),
        }
    return frame, summary


def allocate(available: dict[str, int], n: int, minimum: int = MIN_PER_PROJECT) -> dict[str, int]:
    """Give each project a floor, then fill the remaining slots by frame size."""
    projects = [p for p in PROJECT_ORDER if available.get(p, 0) > 0]
    if n < 1:
        raise ValueError("sample size must be positive")
    if sum(available[p] for p in projects) < n:
        raise ValueError(
            f"frame has {sum(available[p] for p in projects)} cases, fewer than the requested {n}"
        )
    alloc = {p: 0 for p in projects}
    floor_total = sum(min(minimum, available[p]) for p in projects)
    if floor_total <= n:
        for p in projects:
            alloc[p] = min(minimum, available[p])
    # Largest remainder on whatever is still unfilled, capped by unused cases.
    while sum(alloc.values()) < n:
        open_projects = [p for p in projects if alloc[p] < available[p]]
        if not open_projects:
            break
        weight = {p: available[p] - alloc[p] for p in open_projects}
        total = sum(weight.values())
        need = n - sum(alloc.values())
        raw = {p: need * weight[p] / total for p in open_projects}
        take = {p: min(weight[p], int(raw[p])) for p in open_projects}
        for p in open_projects:
            alloc[p] += take[p]
        leftover = n - sum(alloc.values())
        ranked = sorted(open_projects, key=lambda p: (raw[p] - int(raw[p]), available[p], p), reverse=True)
        for p in ranked:
            if leftover == 0:
                break
            if alloc[p] < available[p]:
                alloc[p] += 1
                leftover -= 1
    return alloc


def draw(frame: list[dict], n: int, seed: int) -> list[dict]:
    """Draw ``n`` cases, with a floor per project and the rest by frame size."""
    by_project: dict[str, list[dict]] = {p: [] for p in PROJECT_ORDER}
    for row in frame:
        by_project[row["project"]].append(row)
    rng = random.Random(seed)
    shuffled: dict[str, list[dict]] = {}
    for project in PROJECT_ORDER:
        rows = list(by_project[project])
        rng.shuffle(rows)
        shuffled[project] = rows
    available = {p: len(shuffled[p]) for p in PROJECT_ORDER}
    quotas = allocate(available, n)
    reported = []
    for project in PROJECT_ORDER:
        reported.extend(shuffled[project][: quotas.get(project, 0)])
    rng.shuffle(reported)
    return reported


def assign_cases(
    reported: list[dict],
    raters: list[str],
    *,
    overlap_n: int = OVERLAP_N,
    unique_per_rater: int = UNIQUE_PER_RATER,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Split the sample into cases every rater labels and cases only one rater labels."""
    if len(raters) != N_RATERS:
        raise ValueError(f"need exactly {N_RATERS} raters, got {len(raters)}")
    if len(set(raters)) != len(raters):
        raise ValueError("rater names must be unique")
    need = overlap_n + unique_per_rater * len(raters)
    if len(reported) != need:
        raise ValueError(f"sample has {len(reported)} cases, expected {need}")
    rng = random.Random(seed + 1)
    rows = list(reported)
    rng.shuffle(rows)
    overlap = rows[:overlap_n]
    unique = rows[overlap_n:]
    by_rater = {rater: [] for rater in raters}
    for index, rater in enumerate(raters):
        start = index * unique_per_rater
        by_rater[rater] = unique[start : start + unique_per_rater]
    return overlap, by_rater


def load_processed(project: str) -> dict[str, dict]:
    path = PROCESSED_DIR / f"{project}.jsonl"
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[str(rec["issue_id"])] = rec
            out[rec.get("key", "")] = rec
    return out


def later_record(case: dict, processed: dict[str, dict]) -> dict:
    rec = processed.get(case["key"]) or processed.get(case["key"].lstrip("#"))
    if rec is None:
        # VS Code ids are numeric; instance keys are the issue number.
        rec = processed.get(case["instance_id"].split("-", 1)[1])
    if rec is None:
        return {"t_star": None, "url": case["url"], "reopens": [], "caused_later": [], "source": "tracker"}
    label = rec.get("label") or {}
    reopens = []
    for item in label.get("reopens") or []:
        if item.get("admin_hints"):
            continue
        reopens.append({
            "time": item.get("time"),
            "context": item.get("context") or [],
        })
    return {
        "t_star": rec.get("t_star"),
        "url": rec.get("url") or case["url"],
        "reopens": reopens,
        "caused_later": label.get("caused_later") or [],
        "source": "processed",
    }


def render_packet(case_id: str, case: dict, record: dict) -> str:
    lines = [
        f"# {case_id}",
        "",
        f"- Issue: [{case['key']}]({record['url']})",
        f"- Project: {case['project']}",
        f"- Fix type: {case['fix_type']}",
        f"- Prediction time: {record['t_star'] or 'see the tracker; use the merge of the fix'}",
        "",
        "Read the issue history after the prediction time, then label the explanation",
        "with one of: `correct`, `partial`, `incorrect`, `unjudgeable`.",
        "The codebook is `rq2/PROTOCOL.md`.",
        "",
        "## Explanation",
        "",
        case["explanation"].strip(),
        "",
    ]
    if case.get("recommended_fix"):
        lines += ["## Recommended fix", "", case["recommended_fix"].strip(), ""]
    lines += ["## Later record", ""]
    if record["source"] != "processed":
        lines += [
            "The processed dataset is not on this machine. Open the issue link and read",
            "the comments, the later fix, and any linked follow-up from after the prediction time.",
            "",
        ]
    else:
        if record["reopens"]:
            for item in record["reopens"]:
                lines.append(f"Reopen at {item['time']}:")
                lines.append("")
                if not item["context"]:
                    lines.append("No comment was stored next to this reopen.")
                    lines.append("")
                for comment in item["context"]:
                    body = (comment.get("body") or "").strip()
                    lines.append(f"- {comment.get('time')}: {body}")
                lines.append("")
        else:
            lines.append("No status reopen is stored. Check the caused-later links and the tracker.")
            lines.append("")
        if record["caused_later"]:
            lines.append("Later issues linked as caused by this fix:")
            lines.append("")
            for item in record["caused_later"]:
                lines.append(f"- {item.get('key')} ({item.get('link')}, {item.get('created')})")
            lines.append("")
        lines.append("The stored comments are an excerpt. Confirm the reason on the tracker page.")
        lines.append("")
    return "\n".join(lines)


def write_sample(
    out_dir: Path,
    *,
    results_dir: Path = DEFAULT_RESULTS,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    raters: list[str] | None = None,
    overlap_n: int = OVERLAP_N,
    unique_per_rater: int = UNIQUE_PER_RATER,
) -> dict:
    names = list(raters) if raters else list(PLACEHOLDER_RATERS)
    expected = overlap_n + unique_per_rater * N_RATERS
    if n != expected:
        raise ValueError(f"sample size must be {expected}: {overlap_n} shared cases and {unique_per_rater} per rater")
    frame, summary = load_frame(results_dir)
    reported = draw(frame, n, seed)
    overlap, unique_by_rater = assign_cases(
        reported, names, overlap_n=overlap_n, unique_per_rater=unique_per_rater, seed=seed
    )
    processed = {project: load_processed(project) for project in PROJECT_ORDER}

    out_dir.mkdir(parents=True, exist_ok=True)
    packets = out_dir / "packets"
    cal_dir = out_dir / "calibration"
    for folder in (packets, cal_dir):
        if folder.exists():
            for old in folder.glob("*.md"):
                old.unlink()
        if folder == packets:
            folder.mkdir(exist_ok=True)
    if cal_dir.exists() and not any(cal_dir.iterdir()):
        cal_dir.rmdir()

    def emit(rows: list[dict], prefix: str, folder: Path) -> list[dict]:
        written = []
        for index, case in enumerate(rows, start=1):
            case_id = f"{prefix}-{index:02d}"
            record = later_record(case, processed[case["project"]])
            (folder / f"{case_id}.md").write_text(render_packet(case_id, case, record), encoding="utf-8")
            written.append({
                "case_id": case_id,
                "instance_id": case["instance_id"],
                "project": case["project"],
                "key": case["key"],
                "url": record["url"],
                "t_star": record["t_star"],
            })
        return written

    rep_rows = emit(reported, "RQ2", packets)
    by_instance = {row["instance_id"]: row for row in rep_rows}
    overlap_ids = [by_instance[row["instance_id"]]["case_id"] for row in overlap]
    unique_ids = {
        rater: [by_instance[row["instance_id"]]["case_id"] for row in unique_by_rater[rater]]
        for rater in names
    }
    manifest = {
        "seed": seed,
        "n_reported": len(rep_rows),
        "n_overlap": len(overlap_ids),
        "n_unique_per_rater": unique_per_rater,
        "raters": names,
        "results_dir": str(results_dir),
        "frame": summary,
        "reported_by_project": _counts(rep_rows),
        "overlap": overlap_ids,
        "unique": unique_ids,
        "reported": rep_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_template(out_dir / "ratings_template.csv", [row["case_id"] for row in rep_rows])
    for rater in names:
        case_ids = overlap_ids + unique_ids[rater]
        _write_template(out_dir / f"ratings_{rater}.csv", case_ids)
    for old in out_dir.glob("ratings_*_calibration.csv"):
        old.unlink()
    cal_template = out_dir / "ratings_calibration_template.csv"
    if cal_template.exists():
        cal_template.unlink()
    return manifest


def _counts(rows: list[dict]) -> dict[str, int]:
    counts = {project: 0 for project in PROJECT_ORDER}
    for row in rows:
        counts[row["project"]] += 1
    return counts


def _write_template(path: Path, case_ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "label", "note"])
        for case_id in case_ids:
            writer.writerow([case_id, "", ""])
