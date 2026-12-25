"""Stage 3 LLM predictor and Stage 4 deterministic validator.

Section 2 (preprocessing and RAG) is a separate pipeline. It hands this package
one JSON object per instance that validates as ``PredictorInput``. Until that
export exists, ``tests/fixtures/`` is a stand-in for the same contract.

Run from the repository root with ``PYTHONPATH=src``:

    python -m predictor estimate tests/fixtures --model gpt-4o-mini \\
        --input-cost 0.15 --output-cost 0.60
    python -m predictor run tests/fixtures --out results/predictor/rag.jsonl \\
        --model gpt-4o-mini
"""
