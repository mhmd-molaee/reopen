"""Token counting. One tokenizer for every LLM, so all models get the same
text; budgets leave a margin for models whose tokenizer is less efficient."""
from __future__ import annotations

import re
from functools import lru_cache

from transformers import AutoTokenizer

TOKENIZER = "Alibaba-NLP/gte-modernbert-base"
MARGIN = 0.85


@lru_cache(maxsize=1)
def _tok():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def count(text: str) -> int:
    if not text:
        return 0
    return len(_tok()(text, add_special_tokens=False, verbose=False)["input_ids"])


def budget(n: int) -> int:
    return int(n * MARGIN)


def trim(text: str, n: int, tail: int = 0) -> str:
    """Cut text to about n tokens, keeping the last `tail` tokens as well.

    The text is sliced, not decoded from its tokens: decoding rewrites spaces
    ("a != b" comes back as "a!= b"), which corrupts code.
    """
    spans = _tok()(text, add_special_tokens=False, verbose=False, return_offsets_mapping=True)["offset_mapping"]
    if len(spans) <= n:
        return text
    tail = max(0, min(tail, n - 1))
    keep = max(0, n - tail)
    head = text[:spans[keep - 1][1]] if keep else ""
    end = text[spans[-tail][0]:] if tail else ""
    return f"{head}\n[... {len(spans) - n} tokens cut ...]\n{end}".rstrip()


# trim()'s marker on a line of its own. Lines of a diff start with " ", "+" or "-", so it cannot be code.
CUT_LINE = re.compile(r"^\[\.\.\. \d+ tokens cut \.\.\.\]$", re.M)


def numbered(text: str, start: int, sep: str = ": ") -> str:
    """Lines prefixed with their line number, as the predictor shows them.
    Budgets are counted on this form."""
    return "\n".join(f"{start + i}{sep}{line}" for i, line in enumerate(text.split("\n")))
