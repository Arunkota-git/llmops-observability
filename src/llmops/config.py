from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLMOPS_", env_file=".env", extra="ignore")

    provider: str = "fake"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    request_timeout_s: float = 30.0

    cache_enabled: bool = True
    cache_ttl_s: int = 600
    cache_max_entries: int = 5000
    #: High on purpose. A loose semantic cache answers a question the user did
    #: not ask — an accuracy bug that shows up on the dashboard as a cost win.
    semantic_threshold: float = 0.92

    canary_percent: int = 10

    otlp_endpoint: str | None = None
    service_name: str = "llmops-observability"


def get_settings() -> Settings:
    return Settings()
