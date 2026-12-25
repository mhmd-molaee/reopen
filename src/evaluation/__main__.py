"""CLI: ``python -m evaluation report``."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .report import load_baselines, load_score_file, load_tagra_results, write_report
from .tables import ScoreRow


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="evaluation", description="Metrics and comparison tables")
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="write Markdown, LaTeX, and metrics JSON")
    report.add_argument("--rag", type=Path, default=None, help="RAG InstanceResult JSONL")
    report.add_argument("--diff-only", "--b5", type=Path, default=None, help="B5 (mode diff_only) InstanceResult JSONL")
    report.add_argument("--b4", type=Path, default=None, help="B4 InstanceResult JSONL")
    report.add_argument("--baselines", type=Path, default=None, help="baseline_comparison/output: B1, B2 and B3")
    report.add_argument("--b1", type=Path, default=None, help="directory of Tagra *_temporal.json files")
    report.add_argument("--b2", type=Path, default=None, help="per-project B2 score JSON")
    report.add_argument("--out", type=Path, required=True)
    report.add_argument(
        "--no-spark-reweight",
        action="store_true",
        help="keep stored sample weights instead of applying the Spark prevalence correction",
    )
    args = parser.parse_args(argv)
    baselines: list[ScoreRow] = []
    if args.baselines is not None:
        if args.b1 is not None or args.b2 is not None:
            parser.error("--baselines already holds B1 and B2; drop --b1 and --b2")
        baselines.extend(load_baselines(args.baselines, reweight_spark=not args.no_spark_reweight))
    if args.b1 is not None:
        baselines.extend(load_tagra_results(args.b1))
    if args.b2 is not None:
        baselines.extend(load_score_file(args.b2, method="B2"))
    if args.rag is None and args.diff_only is None and args.b4 is None and not baselines:
        parser.error("pass at least one of --rag, --diff-only, --b4, --baselines, --b1, --b2")
    out = write_report(
        args.out,
        rag_path=args.rag,
        diff_only_path=args.diff_only,
        b4_path=args.b4,
        baselines=baselines,
        reweight_spark=not args.no_spark_reweight,
    )
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
