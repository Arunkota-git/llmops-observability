"""Versioned prompts and canary routing.

A prompt is production code. It changes behaviour, cost and latency, and it
should ship the way code ships: versioned, rolled out to a slice, measured
against the incumbent, promoted or rolled back on evidence.

Bucketing is a **deterministic hash of the user id**, not a coin flip.
Randomising per request means the same user gets version A then B mid-session,
which produces incoherent product behaviour and an experiment whose unit of
analysis is nonsense. Hashing on the user gives a stable assignment, an even
split, and — because the ramp only moves the threshold — no reshuffling of
already-assigned users when you go from 10% to 25%.
"""

from __future__ import annotations

import hashlib

from .models import PromptVersion

CONTROL = "control"
CANARY = "canary"


class PromptRegistry:
    """Versions for one task, with a control and an optional canary."""

    def __init__(
        self, task: str, versions: list[PromptVersion], control: str, canary: str | None = None
    ) -> None:
        if not versions:
            raise ValueError("a registry needs at least one version")
        self.task = task
        self.versions = {v.version: v for v in versions}
        if control not in self.versions:
            raise ValueError(f"control version {control!r} is not registered")
        if canary is not None and canary not in self.versions:
            raise ValueError(f"canary version {canary!r} is not registered")
        self.control = control
        self.canary = canary

    def variant_for(self, user_id: str, canary_percent: int) -> tuple[str, PromptVersion]:
        if self.canary is None or canary_percent <= 0:
            return CONTROL, self.versions[self.control]
        if bucket_of(user_id, self.task) < canary_percent:
            return CANARY, self.versions[self.canary]
        return CONTROL, self.versions[self.control]

    def get(self, version: str) -> PromptVersion:
        return self.versions[version]


def bucket_of(user_id: str, salt: str = "") -> int:
    """Stable 0-99 bucket.

    Salted by task so a user unlucky enough to land in bucket 3 is not in every
    experiment's canary at once — correlated assignment across experiments
    makes their interactions impossible to untangle.
    """
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 100


DEFAULT_REGISTRY = PromptRegistry(
    task="summarise",
    versions=[
        PromptVersion(
            version="v1",
            template=(
                "Summarise the following support ticket for a manager. Be concise and factual.\n\n"
                "{input}"
            ),
            notes="incumbent",
        ),
        PromptVersion(
            version="v2",
            template=(
                "Summarise the support ticket below in at most two sentences. "
                "Lead with the customer's problem, then the action taken. No preamble.\n\n"
                "{input}"
            ),
            notes="canary: tighter instruction, expected to cut completion tokens",
        ),
    ],
    control="v1",
    canary="v2",
)
