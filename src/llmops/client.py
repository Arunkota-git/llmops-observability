"""The instrumented client — where all the pieces meet.

One call does: pick the variant, render the versioned prompt, check the cache,
call the provider (or not), account for tokens and cost, record a span and four
metrics, and return a typed response carrying its own trace id.

That last detail matters more than it looks: a user reporting "the summary was
wrong" hands you the trace id from the response, and you are in the exact span
in seconds. Without it you are grepping by timestamp.
"""

from __future__ import annotations

import time
from typing import Protocol

import httpx
from opentelemetry.trace import Status, StatusCode

from .cache import SemanticCache
from .config import Settings
from .models import CacheStatus, ChatRequest, ChatResponse, Usage
from .pricing import cost_usd, estimate_tokens
from .registry import PromptRegistry, bucket_of
from .telemetry import Metrics, build_tracer


class Provider(Protocol):
    name: str

    def complete(self, prompt: str) -> tuple[str, Usage | None]: ...


class FakeProvider:
    """Deterministic, offline, and *slightly* slow so latency histograms are real."""

    name = "fake"

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def complete(self, prompt: str) -> tuple[str, Usage | None]:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        body = prompt.strip().splitlines()[-1][:160]
        # v2's tighter instruction genuinely produces a shorter completion, so
        # the canary comparison in the CLI shows a real difference rather than
        # a hard-coded one.
        terse = "at most two sentences" in prompt
        summary = f"Summary: {body}" if terse else f"Summary: {body} (details follow) {body}"
        return summary, None


class OpenAIProvider:
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    def complete(self, prompt: str) -> tuple[str, Usage | None]:
        resp = httpx.post(
            f"{self._s.openai_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._s.openai_api_key}"},
            json={
                "model": self._s.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=self._s.request_timeout_s,
        )
        resp.raise_for_status()
        body = resp.json()
        raw_usage = body.get("usage") or {}
        usage = (
            Usage(
                prompt_tokens=raw_usage.get("prompt_tokens", 0),
                completion_tokens=raw_usage.get("completion_tokens", 0),
            )
            if raw_usage
            else None
        )
        return str(body["choices"][0]["message"]["content"]), usage


def build_provider(settings: Settings) -> Provider:
    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLMOPS_PROVIDER=openai but LLMOPS_OPENAI_API_KEY is unset")
        return OpenAIProvider(settings)
    return FakeProvider()


class ObservedLLM:
    def __init__(
        self,
        settings: Settings,
        registry: PromptRegistry,
        provider: Provider | None = None,
        metrics: Metrics | None = None,
        cache: SemanticCache | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.provider = provider or build_provider(settings)
        self.metrics = metrics or Metrics()
        self.cache = cache or SemanticCache(
            settings.cache_ttl_s, settings.cache_max_entries, settings.semantic_threshold
        )
        self.tracing = build_tracer(settings.service_name)
        self.tracer = self.tracing.tracer

    def chat(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        variant, version = self.registry.variant_for(request.user_id, self.settings.canary_percent)
        rendered = version.template.format(input=request.prompt)
        model = self.settings.model

        with self.tracer.start_as_current_span("llm.chat") as span:
            span.set_attribute("gen_ai.system", self.provider.name)
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("llm.task", request.task)
            span.set_attribute("llm.prompt.version", version.version)
            span.set_attribute("llm.variant", variant)
            # The bucket, not the user id: enough to debug an assignment,
            # not enough to identify anyone in the tracing backend.
            span.set_attribute("llm.user.bucket", bucket_of(request.user_id, request.task))

            cached, status = (None, CacheStatus.MISS)
            if self.settings.cache_enabled:
                cached, status = self.cache.get(model, version.version, rendered)
            span.set_attribute("llm.cache", status.value)

            error: str | None = None
            if cached is not None:
                text, usage = cached, Usage()
            else:
                try:
                    text, reported = self.provider.complete(rendered)
                except (httpx.HTTPError, RuntimeError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    span.set_status(Status(StatusCode.ERROR, error))
                    self.metrics.errors.labels(model, request.task, type(exc).__name__).inc()
                    return self._response(
                        "",
                        model,
                        request.task,
                        version.version,
                        variant,
                        status,
                        Usage(),
                        0.0,
                        started,
                        span,
                        error,
                    )
                # Provider-reported usage always wins over the estimate.
                usage = reported or Usage(
                    prompt_tokens=estimate_tokens(rendered),
                    completion_tokens=estimate_tokens(text),
                )
                if self.settings.cache_enabled:
                    self.cache.put(model, version.version, rendered, text)

            cost = cost_usd(model, usage)
            labels = (model, request.task, variant, status.value)
            self.metrics.calls.labels(*labels).inc()
            self.metrics.tokens.labels(*labels, "prompt").inc(usage.prompt_tokens)
            self.metrics.tokens.labels(*labels, "completion").inc(usage.completion_tokens)
            self.metrics.cost_micros.labels(*labels).inc(round(cost * 1e6))

            span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
            span.set_attribute("llm.cost.usd", cost)

            return self._response(
                text,
                model,
                request.task,
                version.version,
                variant,
                status,
                usage,
                cost,
                started,
                span,
                error,
            )

    def _response(
        self, text, model, task, prompt_version, variant, status, usage, cost, started, span, error
    ) -> ChatResponse:
        elapsed = (time.perf_counter() - started) * 1000
        self.metrics.latency.labels(model, task, variant, status.value).observe(elapsed / 1000)
        context = span.get_span_context()
        return ChatResponse(
            text=text,
            model=model,
            prompt_version=prompt_version,
            variant=variant,
            cache=status,
            usage=usage,
            cost_usd=cost,
            latency_ms=round(elapsed, 3),
            trace_id=format(context.trace_id, "032x"),
            error=error,
        )
