from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .client import ObservedLLM
from .config import get_settings
from .models import ChatRequest, ChatResponse
from .registry import DEFAULT_REGISTRY

settings = get_settings()
llm = ObservedLLM(settings, DEFAULT_REGISTRY)

app = FastAPI(
    title="llmops-observability",
    version="0.1.0",
    summary="Traces, metrics, cost accounting, semantic caching and prompt canaries",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "provider": llm.provider.name,
        "model": settings.model,
        "canary_percent": settings.canary_percent,
        "prompt_versions": {
            "control": DEFAULT_REGISTRY.control,
            "canary": DEFAULT_REGISTRY.canary,
        },
        "cache": {
            "enabled": settings.cache_enabled,
            "entries": len(llm.cache),
            "hit_rate": round(llm.cache.hit_rate, 4),
        },
    }


@app.post("/v1/chat", response_model=ChatResponse)
def chat(request: ChatRequest, response: Response) -> ChatResponse:
    result = llm.chat(request)
    # Hand the trace id back in a header as well as the body: a user reporting
    # a bad answer can quote it, and you are in the right span immediately.
    response.headers["X-Trace-Id"] = result.trace_id
    response.headers["X-Prompt-Version"] = result.prompt_version
    return result


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus scrape endpoint, on this service's own registry."""
    return Response(generate_latest(llm.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/prompts")
def prompts() -> dict[str, Any]:
    """Prompts are production code; make the deployed versions inspectable."""
    return {
        "task": DEFAULT_REGISTRY.task,
        "control": DEFAULT_REGISTRY.control,
        "canary": DEFAULT_REGISTRY.canary,
        "canary_percent": settings.canary_percent,
        "versions": [v.model_dump() for v in DEFAULT_REGISTRY.versions.values()],
    }
