from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class CacheStatus(StrEnum):
    MISS = "miss"
    EXACT_HIT = "exact_hit"
    SEMANTIC_HIT = "semantic_hit"


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=20_000)
    task: str = Field(default="summarise", min_length=1, max_length=64)


class ChatResponse(BaseModel):
    text: str
    model: str
    prompt_version: str
    variant: str
    cache: CacheStatus
    usage: Usage
    cost_usd: float
    latency_ms: float
    trace_id: str
    error: str | None = None


class PromptVersion(BaseModel):
    version: str
    template: str
    notes: str = ""


class VariantReport(BaseModel):
    variant: str
    prompt_version: str
    calls: int
    generations: int
    cache_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    #: Averaged over cache misses only. Including hits (which consume zero
    #: tokens) makes a variant look cheaper the more its answers repeat, which
    #: measures the traffic mix rather than the prompt.
    mean_tokens_per_generation: float
    total_cost_usd: float
    cost_per_1k_calls_usd: float
