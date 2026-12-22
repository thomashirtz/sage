from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from sage.agents.result import StepResult

T = TypeVar("T")


class TransformAgent(ABC, Generic[T]):
    """Stateless transformation: one State in, one StepResult[State] out."""

    @abstractmethod
    def run(self, state: T, **kwargs: Any) -> StepResult[T]:
        ...
