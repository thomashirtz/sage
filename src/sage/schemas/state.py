"""Pipeline state passed through all SAGE agents."""

from __future__ import annotations

import copy
import dataclasses
import json
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from sage.lean.schema import VerificationSummary
from sage.schemas.acceptance import StatementAcceptance
from sage.schemas.problem import MathProblem
from sage.schemas.result import Failure, FailureKind


def _empty_verification_summary() -> VerificationSummary:
    return VerificationSummary(outcome="error", compiles=False, is_complete=False)


@dataclass
class State:
    # Identifiers
    problem_id: int
    sample_id: int
    problem_name: str = ""
    uuid: str = field(default_factory=lambda: str(uuid.uuid4())[:16])

    # Problem & formalization content
    informal_statement: str = ""
    informal_proof: str = ""
    formal_statement: str = ""
    initial_formal_statement: str = ""

    original_informal_statement: str = ""
    original_formal_statement: str = ""
    original_informal_proof: str = ""

    # Decomposed stage artifacts
    distilled_proof: str = ""
    preprocessed_statement: str = ""

    # Verification, rating, and correction loop state
    status: str = "init"
    statement_verification: VerificationSummary = field(default_factory=_empty_verification_summary)
    statement_verification_map: dict[str, VerificationSummary] = field(default_factory=dict)
    statement_verification_history: list[dict[str, Any]] = field(default_factory=list)
    statement_rating: dict[str, Any] = field(default_factory=dict)
    rater_correction: str = ""

    correction_round: int = 0
    correction_history: list[dict[str, Any]] = field(default_factory=list)
    correction_retries: int = 0
    correction_exhausted: bool = False
    statement_acceptance: StatementAcceptance = field(default_factory=StatementAcceptance)

    # Audits & post-hoc evaluation payloads
    placeholder_count: int | None = None
    witness: dict[str, Any] = field(default_factory=dict)
    judge: dict[str, Any] = field(default_factory=dict)
    judge_summary: dict[str, Any] = field(default_factory=dict)

    # Traces, metadata, and terminal outcome
    traces: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_failure: Failure | None = None
    succeeded: bool | None = None

    @classmethod
    def from_problem(cls, item: MathProblem, sample_id: int = 0) -> State:
        return cls(
            problem_id=item.id,
            sample_id=sample_id,
            problem_name=item.display_name,
            original_informal_statement=item.informal_statement,
            original_informal_proof=item.informal_proof,
            original_formal_statement=item.formal_statement,
            informal_statement=item.informal_statement,
            informal_proof=item.informal_proof,
            metadata=copy.deepcopy(item.metadata),
        )

    @property
    def problem_slug(self) -> str:
        return f"{self.problem_id:03d}_{self.problem_name}"

    @property
    def human_id(self) -> str:
        return f"p{self.problem_id:03d}_s{self.sample_id:02d}"

    @property
    def short_human_id(self) -> str:
        return f"s{self.sample_id:02d}"

    @property
    def semantic_match_score(self) -> int | None:
        rated = self.statement_rating or {}
        val = rated.get("semantic_match")
        if isinstance(val, dict):
            score = val.get("score")
            return int(score) if score is not None else None
        if val is not None:
            return int(val)
        return None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["statement_acceptance"] = self.statement_acceptance.to_dict()
        d["statement_verification_map"] = {
            key: summary.to_dict() for key, summary in self.statement_verification_map.items()
        }
        d["statement_verification_history"] = [
            {
                **entry,
                "verification": (
                    entry["verification"].to_dict()
                    if isinstance(entry.get("verification"), VerificationSummary)
                    else entry.get("verification")
                ),
            }
            for entry in self.statement_verification_history
        ]
        d.pop("last_failure", None)
        if self.last_failure is not None:
            d["last_failure"] = {
                "kind": self.last_failure.kind.value,
                "message": self.last_failure.message,
                "step": self.last_failure.step,
                "details": self.last_failure.details,
            }
        d["human_id"] = self.human_id
        d["short_human_id"] = self.short_human_id
        d["problem_slug"] = self.problem_slug
        d["verifier_report"] = self.statement_verification.report or ""
        return d

    def to_checkpoint_dict(self, *, slim: bool = False) -> dict[str, Any]:
        if not slim:
            return self.to_dict()
        sv = self.statement_verification
        return {
            "problem_id": self.problem_id,
            "sample_id": self.sample_id,
            "problem_name": self.problem_name,
            "problem_slug": self.problem_slug,
            "human_id": self.human_id,
            "informal_statement": self.informal_statement,
            "formal_statement": self.formal_statement,
            "statement_rating": self.statement_rating,
            "correction_round": self.correction_round,
            "statement_acceptance": self.statement_acceptance.to_dict(),
            "statement_verification": {
                "outcome": sv.outcome,
                "compiles": sv.compiles,
                "is_complete": sv.is_complete,
            },
            "status": self.status,
            "succeeded": self.succeeded,
            "placeholder_count": self.placeholder_count,
            "witness": self.witness,
            "judge": self.judge,
            "judge_summary": self.judge_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> State:
        data = dict(data)
        for derived in ("human_id", "short_human_id", "problem_slug", "verifier_report"):
            data.pop(derived, None)

        last_failure = data.pop("last_failure", None)
        raw_sv = data.pop("statement_verification", None)
        raw_sv_map = data.pop("statement_verification_map", None)
        raw_sv_hist = data.pop("statement_verification_history", None)
        raw_acceptance = data.pop("statement_acceptance", None)

        statement_verification = VerificationSummary.from_dict(raw_sv)
        statement_acceptance = StatementAcceptance.from_dict(
            raw_acceptance if isinstance(raw_acceptance, dict) else None
        )
        statement_verification_map = {
            str(key): VerificationSummary.from_dict(value)
            for key, value in (raw_sv_map or {}).items()
        }
        statement_verification_history = [
            {
                **entry,
                "verification": VerificationSummary.from_dict(entry.get("verification")),
            }
            for entry in (raw_sv_hist or [])
            if isinstance(entry, dict)
        ]

        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        state = cls(
            **filtered,
            statement_verification=statement_verification,
            statement_verification_map=statement_verification_map,
            statement_verification_history=statement_verification_history,
            statement_acceptance=statement_acceptance,
        )

        if isinstance(last_failure, dict):
            state.last_failure = Failure(
                kind=FailureKind(last_failure["kind"]),
                message=last_failure["message"],
                step=last_failure.get("step", ""),
                details=last_failure.get("details"),
            )

        return state

    @classmethod
    def from_json(cls, json_string: str) -> State:
        return cls.from_dict(json.loads(json_string))
