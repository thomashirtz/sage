"""Parse Goedel-SM faithfulness judge output and aggregate multi-query consensus."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sage.utils.json_extract import extract_json

_LEGACY_JUDGEMENT_RE = re.compile(
    r"Judgement:\s*(Appropriate|Inappropriate)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class JudgeQueryResult:
    thought: str
    judgement: str | None  # Appropriate | Inappropriate


def _normalize_judgement(value: Any) -> str | None:
    if value is None:
        return None
    lowered = str(value).strip().lower()
    if lowered == "appropriate":
        return "Appropriate"
    if lowered == "inappropriate":
        return "Inappropriate"
    return None


def parse_judge(text_or_dict: str | dict[str, Any] | None) -> JudgeQueryResult | None:
    """Extract thought and judgement from JSON or legacy Thought/Judgement text."""
    if text_or_dict is None:
        return None
    if isinstance(text_or_dict, dict):
        thought = str(text_or_dict.get("thought") or "")
        judgement = _normalize_judgement(text_or_dict.get("judgement"))
        return JudgeQueryResult(thought=thought, judgement=judgement)

    text = str(text_or_dict).strip()
    if not text:
        return None
    parsed = extract_json(text)
    if isinstance(parsed, dict):
        return parse_judge(parsed)

    matches = _LEGACY_JUDGEMENT_RE.findall(text)
    if not matches:
        return None
    judgement = _normalize_judgement(matches[-1])
    thought_match = re.search(
        r"Thought:\s*(.+?)(?:\n\s*Judgement:|\Z)", text, re.DOTALL | re.IGNORECASE
    )
    thought = thought_match.group(1).strip() if thought_match else ""
    return JudgeQueryResult(thought=thought, judgement=judgement)


def classify_judge_tier(compiles_ok: bool, fc_pass: bool) -> str:
    if compiles_ok and fc_pass:
        return "pass"
    if compiles_ok:
        return "cc_only"
    return "fail"


def build_judge_summary(
    *,
    compiles: bool,
    judgements: list[str | None],
    num_calls: int,
) -> dict[str, Any]:
    appropriate_indices = [i for i, j in enumerate(judgements) if j == "Appropriate"]
    inappropriate_indices = [i for i, j in enumerate(judgements) if j == "Inappropriate"]
    unparsed_indices = [i for i, j in enumerate(judgements) if j is None]

    judgement_counts: dict[str, int] = {}
    for judgement in judgements:
        key = judgement if judgement is not None else "unparsed"
        judgement_counts[key] = judgement_counts.get(key, 0) + 1

    fc_pass = (
        bool(judgements)
        and len(judgements) == num_calls
        and all(j == "Appropriate" for j in judgements)
    )
    pass_ok = compiles and fc_pass

    return {
        "cc": compiles,
        "fc_pass": fc_pass,
        "pass": pass_ok,
        "tier": classify_judge_tier(compiles, fc_pass),
        "num_calls": num_calls,
        "judgement_counts": judgement_counts,
        "appropriate_indices": appropriate_indices,
        "inappropriate_indices": inappropriate_indices,
        "unparsed_indices": unparsed_indices,
    }
