"""Format Lean verifier + semantic rater signals into a corrector briefing."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Sequence

from sage.lean.schema import VerificationSummary

if TYPE_CHECKING:
    from sage.schemas.state import State

_DUAL_HEADER = (
    "Diagnosis from semantic rater + Lean verifier. "
    "Fix both; prioritize semantic match over compilation. "
    "Output a corrected statement signature only — no proof tactics. "
    "Preserve the declaration form of the current code: keep `proof_wanted` "
    "if present, or `theorem … := by sorry` if that is what you were given; "
    "do not convert between these forms."
)

_SYNTAX_HEADER = (
    "Diagnosis from Lean verifier. "
    "Fix compile/syntax errors. "
    "Output a corrected statement signature only — no proof tactics. "
    "Preserve the declaration form of the current code: keep `proof_wanted` "
    "if present, or `theorem … := by sorry` if that is what you were given; "
    "do not convert between these forms."
)

_HISTORY_HEADER = (
    "## Prior failed attempts (do not repeat these mistakes)",
    "You already tried the following statements; they failed verification or semantic review. "
    "Produce a different correction.",
)


class CorrectionContext:
    """Build the corrector briefing string from State and YAML-owned dimension metadata."""

    def __init__(self, dimensions: Sequence[Any]):
        self.dimensions: list[tuple[str, int, bool]] = []
        for i, raw in enumerate(dimensions or ()):
            try:
                if isinstance(raw, (list, tuple)):
                    key = str(raw[0])
                    max_score = int(raw[1])
                    optional = bool(raw[2]) if len(raw) > 2 else False
                else:
                    key = str(raw["key"])
                    max_score = int(raw["max"])
                    optional = bool(raw.get("optional", False))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise ValueError(f"dimensions[{i}] must have key and max") from exc
            self.dimensions.append((key, max_score, optional))

    def build(
        self,
        state: State,
        *,
        rater_correction_verify: bool = False,
        include_rater_correction: bool = True,
        include_semantic_review: bool = True,
        include_suggestions: bool = True,
        history_limit: int = 0,
    ) -> str:
        header = _DUAL_HEADER if include_semantic_review else _SYNTAX_HEADER
        sections: list[str] = [header]

        if include_semantic_review:
            sections.append(self._rater_section(state, include_suggestions=include_suggestions))

        verification = self._verification_sections(
            state,
            rater_correction_verify=rater_correction_verify,
            include_rater_correction=include_rater_correction and include_suggestions,
        )
        rendered = self._render_verification(verification, heading_level=3)
        if rendered:
            sections.append("## Code verification\n\n" + rendered)

        history = self._history_section(state, limit=history_limit)
        if history:
            sections.append(history)

        return "\n\n".join(sections).strip()

    def _rater_section(self, state: State, *, include_suggestions: bool = True) -> str:
        if not self.dimensions:
            raise ValueError(
                "CorrectionContext.dimensions is empty; set dimensions on the rater prompt YAML"
            )
        rated = state.statement_rating or {}
        if not rated:
            raise ValueError("statement_rating is empty but include_semantic_review=True")

        lines: list[str] = ["## Semantic review"]
        for key, max_score, optional in self.dimensions:
            if key not in rated:
                if optional:
                    continue
                raise ValueError(f"statement_rating missing configured dimension {key!r}")
            entry = rated[key]
            score = self._score(entry, key)
            lines.append(f"- {key}: {score}/{max_score}")
            reason = self._field(entry, "reason")
            if reason:
                lines.append(f"  - reason: {reason}")
            if include_suggestions:
                suggestion = self._field(entry, "suggestion")
                if suggestion:
                    lines.append(f"  - suggestion: {suggestion}")

        if include_suggestions:
            if rated.get("confidence") is not None:
                lines.append(f"- confidence: {rated['confidence']}")
            if rated.get("notes"):
                lines.append(f"- notes: {rated['notes']}")

            mismatch = rated.get("mismatch_place")
            if mismatch:
                lines.append("### Mismatch places")
                if isinstance(mismatch, list):
                    lines.extend(f"- {item}" for item in mismatch)
                else:
                    lines.append(f"- {mismatch}")

        return "\n".join(lines)

    @staticmethod
    def _score(entry: Any, key: str) -> int:
        score = entry.get("score") if isinstance(entry, dict) else entry
        if score is None:
            raise ValueError(f"statement_rating[{key!r}] has no score")
        return int(score)

    @staticmethod
    def _field(entry: Any, name: str) -> str:
        if isinstance(entry, dict):
            return str(entry.get(name) or "")
        if name == "reason" and isinstance(entry, str):
            return entry
        return ""

    def _verification_sections(
        self,
        state: State,
        *,
        rater_correction_verify: bool,
        include_rater_correction: bool,
    ) -> dict[str, VerificationSummary]:
        sections: dict[str, VerificationSummary] = {}
        formal = state.statement_verification_map.get("formal_statement") or state.statement_verification
        formal = self._ensure_code(formal, state.formal_statement)
        if self._has_content(formal):
            sections["Current formal statement"] = formal

        if not include_rater_correction:
            return sections

        rated = state.statement_rating or {}
        if rater_correction_verify:
            rc = state.statement_verification_map.get("rater_correction")
            if rc and self._has_content(rc):
                sections["Rater correction attempt"] = rc
        else:
            correction = rated.get("correction")
            if correction:
                sections["Rater suggested fix (reference only)"] = VerificationSummary(
                    outcome="error",
                    compiles=False,
                    is_complete=False,
                    code_used=str(correction).strip(),
                    report="Unverified reference — do not copy blindly.",
                )
        return sections

    def _history_section(self, state: State, *, limit: int) -> str:
        if limit <= 0:
            return ""
        entries = (state.statement_verification_history or [])[-limit:]
        if not entries:
            return ""

        parts: list[str] = list(_HISTORY_HEADER)
        for entry in entries:
            title = str(entry.get("title") or "Prior attempt")
            code = str(entry.get("code") or "")
            summary = self._history_verification(entry)
            summary = self._ensure_code(summary, code)
            parts.append(self._render_verification({title: summary}, heading_level=3))
        return "\n\n".join(parts)

    @staticmethod
    def _history_verification(entry: dict[str, Any]) -> VerificationSummary:
        raw = entry.get("verification")
        if isinstance(raw, VerificationSummary):
            return raw
        if isinstance(raw, dict):
            return VerificationSummary.from_dict(raw)
        return VerificationSummary(outcome="error", compiles=False, is_complete=False)

    @staticmethod
    def _render_verification(
        sections: dict[str, VerificationSummary],
        *,
        heading_level: int = 3,
    ) -> str:
        title_prefix = "#" * heading_level + " "
        parts: list[str] = []
        for title, summary in sections.items():
            lines = [f"{title_prefix}{title}"]
            code = (summary.code_used or "").strip()
            if code:
                lines.extend(["```lean", code, "```"])
            report = (summary.report or "").strip()
            if report:
                lines.append(CorrectionContext._demote_headings(report))
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    @staticmethod
    def _demote_headings(report: str, extra_hashes: str = "##") -> str:
        return "\n".join(
            (extra_hashes + line if line.startswith("##") else line)
            for line in report.splitlines()
        )

    @staticmethod
    def _ensure_code(summary: VerificationSummary, code: str) -> VerificationSummary:
        if (summary.code_used or "").strip():
            return summary
        return replace(summary, code_used=code)

    @staticmethod
    def _has_content(summary: VerificationSummary) -> bool:
        return bool((summary.code_used or "").strip() or (summary.report or "").strip())
