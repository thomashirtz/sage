from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class FailureKind(str, Enum):
    LLM_EXHAUSTED = "llm_exhausted"
    SYSTEM = "system"
    VALIDATION = "validation"


@dataclass
class Failure:
    kind: FailureKind
    message: str
    step: str = ""
    details: dict[str, Any] | None = None


@dataclass
class StepResult(Generic[T]):
    state: T
    failure: Failure | None = None
