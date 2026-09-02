"""Token accounting and cost.

Cost is computed per call and attached to the span, not derived from the
monthly invoice. An invoice tells you that you spent $40,000; a per-call cost
attribute tells you that one prompt version on one endpoint spent it. The
first is an accounting fact, the second is something you can act on.

Prices are a plain table with an `as_of` date, deliberately not fetched at
runtime: a cost figure that silently changes underneath your dashboards is
worse than one that is slightly stale and dated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import Usage


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    prompt: float
    completion: float


AS_OF = "2026-06-01"

PRICES: dict[str, Price] = {
    "gpt-4o-mini": Price(prompt=0.15, completion=0.60),
    "gpt-4o": Price(prompt=2.50, completion=10.00),
    "claude-haiku": Price(prompt=0.80, completion=4.00),
    "claude-sonnet": Price(prompt=3.00, completion=15.00),
    "local-vllm": Price(prompt=0.0, completion=0.0),
    "fake": Price(prompt=0.0, completion=0.0),
}

DEFAULT_PRICE = Price(prompt=1.0, completion=3.0)


def price_for(model: str) -> Price:
    """Unknown models get a conservative default rather than zero.

    Costing an unrecognised model at zero is how a migration quietly stops
    showing up in the spend dashboard.
    """
    return PRICES.get(model, DEFAULT_PRICE)


def cost_usd(model: str, usage: Usage) -> float:
    price = price_for(model)
    return round(
        (usage.prompt_tokens * price.prompt + usage.completion_tokens * price.completion) / 1e6,
        8,
    )


_WORD_RE = re.compile(r"\w+|[^\w\s]")


def estimate_tokens(text: str) -> int:
    """Approximate, and honest about it.

    Roughly one token per word-or-punctuation, floored by a 4-chars-per-token
    estimate for dense text. A real tokenizer is 10-15% more accurate and pins
    you to one provider's vocabulary; for budgeting and dashboards that trade
    is not worth making. Where the provider returns real usage, that wins —
    see `client.py`.
    """
    return max(1, max(len(_WORD_RE.findall(text)), len(text) // 4))
