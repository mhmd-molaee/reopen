"""CLI: ``python -m predictor estimate``, ``run`` and ``vote``."""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from .cost_estimator import estimate_cost
from .llm_client import LLMClient, resolve_model_spec
from .runner import run_batch, run_batch_async


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(prog="predictor", description="Stage 3 predictor and Stage 4 validator")
    sub = parser.add_subparsers(dest="command", required=True)

    estimate = sub.add_parser("estimate", help="estimate tokens and USD before calling a model")
    _add_model_args(estimate)
    estimate.add_argument("inputs", help="PredictorInput JSONL file, or a directory of JSON files")
    estimate.add_argument("--output-tokens", type=int, default=700, help="output tokens budgeted per call")
    estimate.add_argument("--force-mode", choices=["rag", "diff_only", "b4"], default=None)

    run = sub.add_parser("run", help="score a JSONL file, resuming from --out")
    _add_model_args(run)
    run.add_argument("inputs", help="PredictorInput JSONL file, or a directory of JSON files")
    run.add_argument("--out", required=True, help="JSONL file of InstanceResult rows")
    run.add_argument("--force-mode", choices=["rag", "diff_only", "b4"], default=None)
    run.add_argument("--limit", type=int, default=None, help="stop after this many new instances")
    run.add_argument("--concurrency", type=int, default=1, help="use an async pool when greater than 1")

    voting = sub.add_parser("vote", help="majority vote of repeated runs (InstanceResult.decision)")
    voting.add_argument("runs", nargs="+", help="InstanceResult JSONL files of runs on the same inputs")
    voting.add_argument("--out", required=True, help="JSONL file of voted rows")

    args = parser.parse_args(argv)
    if args.command == "vote":
        from .vote import load, vote, write

        voted = vote([load(r) for r in args.runs])
        write(voted, args.out)
        print(f"voted={len(voted)} reopen={sum(r.decision == 'reopen' for r, _, _ in voted)} out={args.out}")
        return 0
    spec = resolve_model_spec(
        args.model,
        kind=args.kind,
        provider=args.provider,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
        input_cost=args.input_cost,
        output_cost=args.output_cost,
        max_output_tokens=args.max_output_tokens,
    )
    if args.command == "estimate":
        print(
            estimate_cost(
                args.inputs,
                spec,
                output_tokens_per_call=args.output_tokens,
                force_mode=args.force_mode,
            ).render()
        )
        return 0

    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    client = LLMClient(spec)
    if args.concurrency == 1:
        stats = run_batch(args.inputs, args.out, client, force_mode=args.force_mode, limit=args.limit)
    else:
        stats = asyncio.run(
            run_batch_async(
                args.inputs,
                args.out,
                client,
                force_mode=args.force_mode,
                limit=args.limit,
                concurrency=args.concurrency,
            )
        )
    print(
        f"completed={stats.completed} skipped={stats.skipped} failed={stats.failed} "
        f"schema_retries={stats.schema_retries} disagreements={stats.disagreements} "
        f"overrides={stats.overrides} tokens={stats.prompt_tokens}+{stats.completion_tokens} "
        f"out={stats.output_path}"
    )
    return 1 if stats.failed and not stats.completed else 0


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--kind", choices=["frontier", "local"], default="frontier")
    parser.add_argument(
        "--provider",
        choices=["openai_compatible", "anthropic", "gemini", "litellm"],
        default="openai_compatible",
        help="anthropic, gemini, and litellm need the litellm package; "
        "openai_compatible covers OpenAI and a local Ollama/vLLM server",
    )
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible base URL, no /chat/completions suffix")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--input-cost", type=float, default=None, help="USD per 1M input tokens")
    parser.add_argument("--output-cost", type=float, default=None, help="USD per 1M output tokens")
    parser.add_argument("--max-output-tokens", type=int, default=2048)


if __name__ == "__main__":
    sys.exit(main())
