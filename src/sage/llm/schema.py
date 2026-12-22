from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

AttemptOutcome = Literal["validation_failed", "http_error", "success", "exhausted"]


class GenerationAborted(Exception):
    """Raised when a stream is closed early (wall-clock cap, repeat loop, or cancel)."""

    def __init__(
        self,
        message: str,
        *,
        partial_content: str = "",
        partial_thoughts: str = "",
        exhaustion_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.partial_content = partial_content
        self.partial_thoughts = partial_thoughts
        self.exhaustion_reason = exhaustion_reason


@dataclass
class AttemptRecord:
    attempt: int
    outcome: AttemptOutcome
    duration_seconds: float
    error_type: str | None = None
    error_message: str | None = None
    content: str = ""
    thoughts: str = ""
    code: str = ""
    json_data: Any = None
    raw_content: str = ""
    finish_reason: str | None = None
    seed_str: str | None = None


@dataclass
class LLMResponse:
    content: str
    thoughts: str = ""
    code: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    json_data: None | list[Any] | dict[str, Any] = None
    all_code_blocks: dict[str, list[str]] = field(default_factory=dict)
    is_error: bool = False
    attempts: list[AttemptRecord] = field(default_factory=list)
