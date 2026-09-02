"""`python -m llmops.cli replay -n 2000`

Runs a synthetic workload with a realistic repeat distribution and prints the
per-variant comparison a promote/rollback decision actually needs: cache hit
rate, p50 and p95 latency, mean tokens, and cost per 1,000 calls.

Cost per 1,000 calls rather than cost per token, because per-token cost is the
number that makes a verbose prompt look cheap.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict

from .cache import SemanticCache
from .client import ObservedLLM
from .config import get_settings
from .models import ChatRequest, ChatResponse, VariantReport
from .registry import DEFAULT_REGISTRY

TICKETS = [
    "Card declined twice at checkout, customer is angry and wants a callback",
    "Refund not received after ten days, customer threatening a chargeback",
    "Duplicate charge on the same order, customer wants one reversed",
    "Payout is late and the merchant cannot pay staff this week",
    "Customer cannot log in after changing their email address",
    "Subscription renewed after cancellation, customer wants it refunded",
]

# Near-duplicates: the traffic a semantic cache exists for.
PARAPHRASES = [
    "Card was declined twice during checkout and the customer is upset, wants a call",
    "The refund has not arrived after 10 days and they are threatening a chargeback",
]


def workload(n: int, seed: int) -> list[ChatRequest]:
    rng = random.Random(seed)
    pool = TICKETS + PARAPHRASES
    return [
        ChatRequest(user_id=f"u{rng.randint(1, 400):04d}", prompt=rng.choice(pool))
        for _ in range(n)
    ]


def summarise(responses: list[ChatResponse]) -> list[VariantReport]:
    grouped: dict[tuple[str, str], list[ChatResponse]] = defaultdict(list)
    for r in responses:
        grouped[(r.variant, r.prompt_version)].append(r)

    reports = []
    for (variant, version), rows in sorted(grouped.items()):
        latencies = sorted(r.latency_ms for r in rows)
        total_cost = sum(r.cost_usd for r in rows)
        generations = [r for r in rows if r.cache == "miss"]
        reports.append(
            VariantReport(
                variant=variant,
                prompt_version=version,
                calls=len(rows),
                generations=len(generations),
                cache_hit_rate=round(sum(r.cache != "miss" for r in rows) / len(rows), 4),
                p50_latency_ms=round(statistics.median(latencies), 3),
                p95_latency_ms=round(latencies[max(0, int(len(latencies) * 0.95) - 1)], 3),
                mean_tokens_per_generation=round(
                    sum(r.usage.total for r in generations) / len(generations), 2
                )
                if generations
                else 0.0,
                total_cost_usd=round(total_cost, 6),
                cost_per_1k_calls_usd=round(total_cost / len(rows) * 1000, 4),
            )
        )
    return reports


def cmd_replay(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.canary_percent = args.canary_percent
    settings.cache_enabled = not args.no_cache

    llm = ObservedLLM(settings, DEFAULT_REGISTRY)
    responses = [llm.chat(request) for request in workload(args.n, args.seed)]
    reports = summarise(responses)

    if args.json:
        print(json.dumps([r.model_dump() for r in reports], indent=2))
        return 0

    print(
        f"{'variant':<9}{'version':<9}{'calls':>7}{'gens':>6}{'hit%':>8}{'p50ms':>9}"
        f"{'p95ms':>9}{'tok/gen':>9}{'$/1k':>10}"
    )
    for r in reports:
        print(
            f"{r.variant:<9}{r.prompt_version:<9}{r.calls:>7}{r.generations:>6}"
            f"{r.cache_hit_rate * 100:>7.1f}%{r.p50_latency_ms:>9.2f}{r.p95_latency_ms:>9.2f}"
            f"{r.mean_tokens_per_generation:>9.1f}{r.cost_per_1k_calls_usd:>10.4f}"
        )

    total = sum(r.total_cost_usd for r in reports)
    uncached = _cost_without_cache(settings, args)
    print(f"\n  cache hit rate     {llm.cache.hit_rate:.1%}  ({len(llm.cache)} entries)")
    print(f"  spend              ${total:.6f}")
    print(f"  spend without cache ${uncached:.6f}")
    if uncached:
        print(f"  saved by caching   {(1 - total / uncached):.1%}")
    return 0


def _cost_without_cache(settings, args) -> float:
    settings = settings.model_copy(update={"cache_enabled": False})
    llm = ObservedLLM(settings, DEFAULT_REGISTRY, cache=SemanticCache(ttl_s=0))
    return sum(llm.chat(request).cost_usd for request in workload(args.n, args.seed))


def cmd_buckets(args: argparse.Namespace) -> int:
    """Show that assignment is stable and the split is even."""
    from .registry import bucket_of

    counts = [0] * 10
    for i in range(args.n):
        counts[bucket_of(f"u{i:05d}", "summarise") // 10] += 1
    print("decile distribution over", args.n, "users:")
    for i, count in enumerate(counts):
        bar = "#" * round(count / args.n * 200)
        print(f"  {i * 10:>3}-{i * 10 + 9:<3} {count:>7} {bar}")
    print("\n  stability check (same user, ten lookups):")
    print("   ", [bucket_of("u00042", "summarise") for _ in range(10)])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llmops")
    sub = parser.add_subparsers(dest="command", required=True)

    p_replay = sub.add_parser("replay", help="run a workload and compare variants")
    p_replay.add_argument("-n", type=int, default=2000)
    p_replay.add_argument("--seed", type=int, default=5)
    p_replay.add_argument("--canary-percent", type=int, default=20)
    p_replay.add_argument("--no-cache", action="store_true")
    p_replay.add_argument("--json", action="store_true")
    p_replay.set_defaults(func=cmd_replay)

    p_buckets = sub.add_parser("buckets", help="show canary bucket distribution and stability")
    p_buckets.add_argument("-n", type=int, default=10_000)
    p_buckets.set_defaults(func=cmd_buckets)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
