"""Statement correction-loop acceptance state."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

AcceptanceStatus = Literal["pending", "disabled", "passed", "failed"]


@dataclass
class StatementAcceptance:
    control_syntax: bool = False
    control_semantic: bool = False
    syntax_ok: bool | None = None
    semantic_ok: bool | None = None
    status: AcceptanceStatus = "pending"

    def loop_on(self) -> bool:
        return self.control_syntax or self.control_semantic

    def criteria_met(self) -> bool | None:
        if not self.loop_on():
            return None
        checks: list[bool | None] = []
        if self.control_syntax:
            checks.append(self.syntax_ok)
        if self.control_semantic:
            checks.append(self.semantic_ok)
        if any(c is None for c in checks):
            return None
        return all(bool(c) for c in checks)

    def needs_correction(self) -> bool:
        """True when controlled acceptance checks are not all satisfied."""
        if not self.loop_on():
            return False
        return self.criteria_met() is not True

    def settle(self, *, status: AcceptanceStatus) -> None:
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StatementAcceptance:
        if not data:
            return cls()
        status = data.get("status", "pending")
        if status not in ("pending", "disabled", "passed", "failed"):
            status = "pending"
        return cls(
            control_syntax=bool(data.get("control_syntax", False)),
            control_semantic=bool(data.get("control_semantic", False)),
            syntax_ok=_opt_bool(data.get("syntax_ok")),
            semantic_ok=_opt_bool(data.get("semantic_ok")),
            status=status,
        )

    @classmethod
    def from_loop_cfg(
        cls,
        *,
        enabled: bool,
        include_semantic_review: bool,
    ) -> StatementAcceptance:
        if not enabled:
            return cls(control_syntax=False, control_semantic=False)
        return cls(
            control_syntax=True,
            control_semantic=bool(include_semantic_review),
        )


def _opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)
