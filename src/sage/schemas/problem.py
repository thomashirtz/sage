from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MathProblem:
    id: int
    informal_statement: str
    informal_proof: str = ""
    name: str = ""
    formal_statement: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.name or str(self.metadata.get("name") or self.id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
