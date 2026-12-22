from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from sage.lean.registry import ErrorCategory

Outcome = Literal["success", "incomplete", "error"]
FailureSource = Literal["input", "system"]
PlaceholderKind = Literal["sorry", "admit", "axiom", "proof_wanted"]

_ERROR_SEVERITIES = frozenset({"error", "fatal"})


@dataclass
class LeanDiagnostic:
    line: int
    column: int
    severity: str
    text: str
    category: ErrorCategory | None
    category_reason: str
    raw_data: dict[str, Any]

    @property
    def gravity(self) -> int:
        return self.category.gravity if self.category else 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value if self.category else None
        d["gravity"] = self.gravity
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeanDiagnostic:
        from sage.lean.registry import parse_error_category

        return cls(
            line=data.get("line", 0),
            column=data.get("column", 0),
            severity=data.get("severity", "error"),
            text=str(data.get("text", "")),
            category=parse_error_category(data.get("category")),
            category_reason=data.get("category_reason", ""),
            raw_data=data.get("raw_data") or {},
        )


@dataclass
class Failure:
    source: FailureSource
    reason: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Failure:
        return cls(source=data["source"], reason=data["reason"], message=data["message"])


@dataclass
class Placeholder:
    kind: PlaceholderKind
    line: int
    column: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Placeholder:
        return cls(
            kind=data["kind"],
            line=data.get("line", 0),
            column=data.get("column", 0),
            text=data.get("text", ""),
        )


@dataclass
class ExecutionMeta:
    project_path: str
    temp_file: str | None
    exit_code: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pick_primary_diagnostic(diagnostics: list[LeanDiagnostic]) -> LeanDiagnostic | None:
    for diag in diagnostics:
        if diag.severity in _ERROR_SEVERITIES:
            return diag
    return None


@dataclass
class VerificationResult:
    outcome: Outcome
    placeholders: list[Placeholder] = field(default_factory=list)
    failure: Failure | None = None
    runtime: float = 0.0
    code_used: str = ""
    diagnostics: list[LeanDiagnostic] = field(default_factory=list)
    raw_log: list[dict[str, Any]] | None = None
    execution: ExecutionMeta | None = None

    @property
    def compiles(self) -> bool:
        return self.outcome in ("success", "incomplete")

    @property
    def is_complete(self) -> bool:
        return self.outcome == "success"

    @property
    def lean_rejected(self) -> bool:
        return bool(self.errors)

    @property
    def errors(self) -> list[LeanDiagnostic]:
        return [d for d in self.diagnostics if d.severity in _ERROR_SEVERITIES]

    @property
    def warnings(self) -> list[LeanDiagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    def summary(self) -> VerificationSummary:
        return VerificationSummary.from_result(self)

    def to_dict(self, *, include_derived: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "outcome": self.outcome,
            "placeholders": [p.to_dict() for p in self.placeholders],
            "failure": self.failure.to_dict() if self.failure else None,
            "runtime": round(self.runtime, 3),
            "code_used": self.code_used,
            "diagnostics": [diag.to_dict() for diag in self.diagnostics],
            "raw_log": self.raw_log,
            "execution": self.execution.to_dict() if self.execution else None,
        }
        if include_derived:
            d["compiles"] = self.compiles
            d["is_complete"] = self.is_complete
            d["lean_rejected"] = self.lean_rejected
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationResult:
        stored = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for key in stored:
            if key not in data:
                continue
            val = data[key]
            if key == "placeholders":
                kwargs[key] = [Placeholder.from_dict(p) for p in val or []]
            elif key == "failure" and val:
                kwargs[key] = Failure.from_dict(val)
            elif key == "diagnostics":
                kwargs[key] = [LeanDiagnostic.from_dict(d) for d in val or []]
            elif key == "execution" and val:
                kwargs[key] = ExecutionMeta(**val)
            else:
                kwargs[key] = val
        return cls(**kwargs)


@dataclass
class VerificationSummary:
    outcome: Outcome
    compiles: bool
    is_complete: bool
    report: str = ""
    code_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> VerificationSummary:
        if not data:
            return cls(outcome="error", compiles=False, is_complete=False)
        return cls(
            outcome=data.get("outcome", "error"),
            compiles=bool(data.get("compiles", False)),
            is_complete=bool(data.get("is_complete", False)),
            report=str(data.get("report", "")),
            code_used=str(data.get("code_used", "")),
        )

    @classmethod
    def from_result(cls, result: VerificationResult) -> VerificationSummary:
        from sage.lean.briefing import format_verifier_briefing

        return cls(
            outcome=result.outcome,
            compiles=result.compiles,
            is_complete=result.is_complete,
            report=format_verifier_briefing(result),
            code_used=result.code_used,
        )
