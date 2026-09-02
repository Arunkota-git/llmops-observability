"""OpenTelemetry traces and Prometheus metrics.

Traces and metrics answer different questions and you need both. A trace tells
you why *this* request was slow; a histogram tells you whether p95 moved this
week. Logs alone tell you neither at any useful scale.

Attribute names follow the OpenTelemetry `gen_ai.*` semantic conventions where
they exist, so the spans mean the same thing in any backend rather than only
in a bespoke dashboard.

Deliberately absent from every span and every metric label: prompt text and
completion text. Two reasons — a span carrying customer text turns the tracing
backend into a PII store with a different retention policy, and unbounded label
values are the fastest way to blow up a Prometheus cardinality budget.
"""

from __future__ import annotations

from dataclasses import dataclass

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import CollectorRegistry, Counter, Histogram

# Latency buckets chosen for LLM traffic. The default Prometheus buckets top
# out at 10s, which puts every slow generation in +Inf and makes p95 useless
# exactly when you need it.
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


class Metrics:
    """Own the registry rather than using the global default.

    A module-level default registry makes tests order-dependent and stops two
    instances coexisting in one process. Passing a registry costs one argument
    and removes a class of flake.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        labels = ["model", "task", "variant", "cache"]

        self.calls = Counter("llm_calls_total", "LLM calls", labels, registry=self.registry)
        self.errors = Counter(
            "llm_errors_total",
            "LLM calls that failed",
            ["model", "task", "kind"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "llm_request_duration_seconds",
            "End-to-end latency including cache lookup",
            labels,
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.tokens = Counter(
            "llm_tokens_total", "Tokens consumed", [*labels, "direction"], registry=self.registry
        )
        # Cost as a Counter of micro-USD: Prometheus counters are float64, and
        # accumulating fractions of a cent loses precision over a long scrape
        # history. Integers of a small unit do not.
        self.cost_micros = Counter(
            "llm_cost_micro_usd_total",
            "Cost in millionths of a USD",
            labels,
            registry=self.registry,
        )


@dataclass
class Tracing:
    """Tracer plus the handles needed to assert on what it produced."""

    tracer: trace.Tracer
    provider: TracerProvider
    exporter: InMemorySpanExporter | None = None

    def flush(self, timeout_ms: int = 5000) -> None:
        self.provider.force_flush(timeout_ms)

    def finished_spans(self):
        """Spans recorded so far. Empty unless an in-memory exporter is in use."""
        self.flush()
        return list(self.exporter.get_finished_spans()) if self.exporter else []


def build_tracer(
    service_name: str = "llmops-observability", exporter: object | None = None
) -> Tracing:
    """Return a tracer and, in test mode, the in-memory exporter to assert on.

    The exporter is injectable so tests assert on real spans rather than
    mocking the tracer — the span attributes *are* the contract with the
    observability platform, so they deserve tests.

    The in-memory exporter uses a `SimpleSpanProcessor`: synchronous export
    means a test never has to guess whether a batch has flushed. Real
    exporters keep `BatchSpanProcessor`, because a synchronous network export
    on the request path is a latency bug.
    """
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    memory_exporter: InMemorySpanExporter | None = None
    if exporter is None:
        memory_exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
    elif exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:  # pragma: no cover - an OTLP exporter supplied by the caller
        provider.add_span_processor(BatchSpanProcessor(exporter))  # type: ignore[arg-type]
    return Tracing(
        tracer=provider.get_tracer("llmops"), provider=provider, exporter=memory_exporter
    )
