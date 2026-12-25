"""CLI for the RQ2 manual check.

    python -m rq2 sample --out results/rq2 --raters a,b,c,d
    python -m rq2 score --dir results/rq2
    python -m rq2 score --dir results/rq2 --adjudicated results/rq2/adjudicated.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for entry in (ROOT, SRC):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from .sample import DEFAULT_N, DEFAULT_RESULTS, DEFAULT_SEED, write_sample
from .score import format_report, load_manifest, load_rating_dir, read_ratings, score, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rq2", description="RQ2 sample and rater agreement")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="draw the shared and single-rated cases")
    sample.add_argument("--out", type=Path, default=Path("results/rq2"))
    sample.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    sample.add_argument("--n", type=int, default=DEFAULT_N)
    sample.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sample.add_argument("--raters", default="", help="comma-separated names; writes a blank sheet for each")

    scored = sub.add_parser("score", help="Fleiss' kappa, and accuracy once labels are adjudicated")
    scored.add_argument("--dir", type=Path, required=True)
    scored.add_argument("--adjudicated", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "sample":
        raters = [name.strip() for name in args.raters.split(",") if name.strip()]
        manifest = write_sample(
            args.out, results_dir=args.results, n=args.n, seed=args.seed, raters=raters or None
        )
        print(
            f"Wrote {manifest['n_reported']} cases to {args.out}: "
            f"{manifest['n_overlap']} shared by all four raters, "
            f"{manifest['n_unique_per_rater']} unique cases for each rater."
        )
        print("Cases by project:")
        for project, count in manifest["reported_by_project"].items():
            frame = manifest["frame"][project]["flagged_and_failed"]
            print(f"  {project}: {count} of {frame}")
        print(
            f"Each rater labels the {manifest['n_overlap']} shared cases "
            f"and their own {manifest['n_unique_per_rater']}. Read rq2/PROTOCOL.md before rating."
        )
        return 0

    ratings = load_rating_dir(args.dir)
    adjudicated = read_ratings(args.adjudicated) if args.adjudicated else None
    report = score(ratings, load_manifest(args.dir), adjudicated)
    write_report(report, args.dir / "agreement.json")
    print(format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
