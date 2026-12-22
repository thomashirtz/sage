"""Blind position-swapped A/B formalization comparison (Pairwise Win Rate)."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sage.llm import LLM, LLMResponse
from sage.llm.validators import LLMResponseValidator
from sage.utils.json_extract import extract_json
from sage.utils.judge_io import load_judge
from sage.utils.samples import compiles, formal_text, informal_text, is_sample_json

PREFERENCES = ("much_better", "better", "similar", "worse", "much_worse")
PREFERENCE_INVERSE = {
    "much_better": "much_worse",
    "better": "worse",
    "similar": "similar",
    "worse": "better",
    "much_worse": "much_better",
}
MARGIN_SCORE = {"much_better": 2, "better": 1, "similar": 0, "worse": -1, "much_worse": -2}
SCORE_TO_PREFERENCE = {score: pref for pref, score in MARGIN_SCORE.items()}

_WINNER_RE = re.compile(r'"winner"\s*:\s*"(A|B|tie)"', re.IGNORECASE)
_PREFERENCE_RE = re.compile(
    r'"preference"\s*:\s*"(much_better|better|similar|worse|much_worse)"',
    re.IGNORECASE,
)


def preference_to_winner(preference: str) -> str:
    if preference in ("much_better", "better"):
        return "A"
    if preference in ("worse", "much_worse"):
        return "B"
    return "tie"


def preference_to_run_winner(preference: str) -> str:
    winner = preference_to_winner(preference)
    if winner == "A":
        return "run_a"
    if winner == "B":
        return "run_b"
    return "tie"


def _round_toward_zero(score: float) -> int:
    if score > 0:
        return math.floor(score + 1e-9)
    if score < 0:
        return math.ceil(score - 1e-9)
    return 0


def smooth_position_swap_preference(pref_ab: str | None, pref_ba: str | None) -> str | None:
    """Combine AB + BA preferences on the run_a axis, rounding mean toward zero."""
    ab_ok = pref_ab in PREFERENCES
    ba_ok = pref_ba in PREFERENCES
    if ab_ok and ba_ok:
        mean = (MARGIN_SCORE[pref_ab] + MARGIN_SCORE[PREFERENCE_INVERSE[pref_ba]]) / 2
        return SCORE_TO_PREFERENCE[_round_toward_zero(mean)]
    if ab_ok:
        return pref_ab
    if ba_ok:
        return PREFERENCE_INVERSE[pref_ba]
    return None


def combine_position_swap(win_ab: str | None, win_ba: str | None) -> str:
    if win_ab == "A" and win_ba == "B":
        return "run_a"
    if win_ab == "B" and win_ba == "A":
        return "run_b"
    if win_ab == "tie" and win_ba == "tie":
        return "tie"
    return "inconsistent"


@dataclass(frozen=True)
class PairwiseResult:
    winner: str | None
    preference: str | None
    reason: str
    thoughts: str
    trace: dict[str, Any]


def _normalize_preference(value: Any) -> str | None:
    if value is None:
        return None
    pref = str(value).strip().lower()
    return pref if pref in PREFERENCES else None


def parse_pairwise_winner(text_or_dict: str | dict[str, Any] | None) -> PairwiseResult | None:
    if text_or_dict is None:
        return None
    if isinstance(text_or_dict, dict):
        reason = str(text_or_dict.get("reason") or "")
        preference = _normalize_preference(text_or_dict.get("preference"))
        if preference is not None:
            return PairwiseResult(
                winner=preference_to_winner(preference),
                preference=preference,
                reason=reason,
                thoughts="",
                trace={},
            )
        winner_raw = text_or_dict.get("winner")
        if winner_raw is None:
            return None
        winner = str(winner_raw).strip().upper()
        if winner == "TIE":
            return PairwiseResult(winner="tie", preference=None, reason=reason, thoughts="", trace={})
        if winner in ("A", "B"):
            return PairwiseResult(winner=winner, preference=None, reason=reason, thoughts="", trace={})
        return None

    text = str(text_or_dict).strip()
    if not text:
        return None
    parsed = extract_json(text)
    if isinstance(parsed, dict):
        return parse_pairwise_winner(parsed)
    pref_match = _PREFERENCE_RE.search(text)
    if pref_match:
        preference = pref_match.group(1).lower()
        return PairwiseResult(
            winner=preference_to_winner(preference),
            preference=preference,
            reason="",
            thoughts="",
            trace={},
        )
    match = _WINNER_RE.search(text)
    if not match:
        return None
    winner = match.group(1).upper()
    return PairwiseResult(
        winner=winner if winner != "TIE" else "tie",
        preference=None,
        reason="",
        thoughts="",
        trace={},
    )


def _appropriate_count(path: Path, payload: dict[str, Any]) -> int:
    judge = load_judge(path, payload) or {}
    judgements = judge.get("judgements")
    if not isinstance(judgements, list):
        return 0
    return sum(1 for j in judgements if j == "Appropriate")


def list_problem_slugs(run_dir: Path) -> list[str]:
    data_dir = run_dir / "data"
    if not data_dir.is_dir():
        return []
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir())


def list_sample_paths(run_dir: Path, problem_slug: str) -> list[Path]:
    problem_dir = run_dir / "data" / problem_slug
    if not problem_dir.is_dir():
        return []
    return sorted(p for p in problem_dir.glob("sample_*.json") if is_sample_json(p))


def select_representative_sample(
    sample_paths: list[Path],
    *,
    problem_slug: str,
    seed: int,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    if not sample_paths:
        raise ValueError(f"No samples for {problem_slug}")

    loaded = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in sample_paths]
    counts = [_appropriate_count(path, payload) for path, payload in loaded]
    max_count = max(counts)
    pool = [(path, payload) for (path, payload), count in zip(loaded, counts) if count == max_count]

    reason = "max_appropriate"
    if max_count == 0:
        compiling = [(path, payload) for path, payload in pool if compiles(payload)]
        if compiling:
            pool = compiling
            reason = "compile_fallback"

    rng = random.Random(seed + sum(ord(c) for c in problem_slug))
    path, payload = rng.choice(pool)
    meta = {
        "sample_id": int(payload.get("sample_id", 0)),
        "appropriate_count": _appropriate_count(path, payload),
        "pool_size": len(pool),
        "selection_reason": reason,
        "compiles": compiles(payload),
    }
    return path, payload, meta


def _order_record(result: PairwiseResult) -> dict[str, Any]:
    record: dict[str, Any] = {"winner": result.winner, "reason": result.reason}
    if result.thoughts:
        record["thoughts"] = result.thoughts
    if result.preference:
        record["preference"] = result.preference
    if result.reason in ("llm_error", "parse_error") and result.trace:
        record["trace"] = result.trace
    return record


def resolve_pairwise(
    result_ab: PairwiseResult,
    result_ba: PairwiseResult | None,
    *,
    position_swap: bool,
) -> tuple[str, str | None, dict[str, Any]]:
    extra: dict[str, Any] = {}
    if position_swap and result_ba is not None:
        if result_ab.preference or result_ba.preference:
            pref = smooth_position_swap_preference(result_ab.preference, result_ba.preference)
            if pref is None:
                return "error", None, extra
            if result_ab.preference and result_ba.preference:
                extra["preference_raw_ab"] = result_ab.preference
                extra["preference_raw_ba"] = result_ba.preference
                extra["votes_disagreed"] = (
                    result_ba.preference != PREFERENCE_INVERSE.get(result_ab.preference)
                )
            return preference_to_run_winner(pref), pref, extra
        return combine_position_swap(result_ab.winner, result_ba.winner), None, extra

    if result_ab.preference:
        return preference_to_run_winner(result_ab.preference), result_ab.preference, extra
    if result_ab.winner == "A":
        return "run_a", None, extra
    if result_ab.winner == "B":
        return "run_b", None, extra
    if result_ab.winner == "tie":
        return "tie", None, extra
    return "error", None, extra


def aggregate_pairwise(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n_problems": 0, "run_a_wins": 0, "run_b_wins": 0, "ties": 0, "inconsistent": 0, "errors": 0}
    counts: dict[str, int] = {}
    for row in results:
        key = row.get("winner", "error")
        counts[key] = counts.get(key, 0) + 1
    decided = counts.get("run_a", 0) + counts.get("run_b", 0) + counts.get("tie", 0)
    summary: dict[str, Any] = {
        "n_problems": n,
        "run_a_wins": counts.get("run_a", 0),
        "run_b_wins": counts.get("run_b", 0),
        "ties": counts.get("tie", 0),
        "inconsistent": counts.get("inconsistent", 0),
        "errors": counts.get("error", 0),
        "run_a_win_rate": counts.get("run_a", 0) / decided if decided else 0.0,
        "run_b_win_rate": counts.get("run_b", 0) / decided if decided else 0.0,
        "tie_rate": counts.get("tie", 0) / decided if decided else 0.0,
    }
    graded = [row for row in results if row.get("preference") in PREFERENCES]
    if graded:
        n_graded = len(graded)
        summary["preference_distribution"] = {
            pref: sum(1 for row in graded if row["preference"] == pref) / n_graded
            for pref in PREFERENCES
        }
        summary["mean_margin"] = sum(MARGIN_SCORE[row["preference"]] for row in graded) / n_graded
    return summary


def compare_problem(
    agent: PairwiseJudgeAgent,
    run_a: Path,
    run_b: Path,
    problem_slug: str,
    *,
    seed: int = 0,
    position_swap: bool = True,
) -> dict[str, Any]:
    paths_a = list_sample_paths(run_a, problem_slug)
    paths_b = list_sample_paths(run_b, problem_slug)
    _, payload_a, meta_a = select_representative_sample(paths_a, problem_slug=problem_slug, seed=seed)
    _, payload_b, meta_b = select_representative_sample(paths_b, problem_slug=problem_slug, seed=seed + 1)

    informal = informal_text(payload_a) or informal_text(payload_b)
    formal_a = formal_text(payload_a)
    formal_b = formal_text(payload_b)
    if not informal or not formal_a or not formal_b:
        return {"problem_slug": problem_slug, "winner": "error", "error": "missing text"}

    result_ab = agent.compare(
        informal_statement=informal,
        formalization_a=formal_a,
        formalization_b=formal_b,
        problem_key=problem_slug,
        order_tag="ab",
    )
    record: dict[str, Any] = {
        "problem_slug": problem_slug,
        "informal_statement": informal,
        "run_a": {"formal_statement": formal_a, "selection": meta_a},
        "run_b": {"formal_statement": formal_b, "selection": meta_b},
        "order_ab": _order_record(result_ab),
    }

    if position_swap:
        result_ba = agent.compare(
            informal_statement=informal,
            formalization_a=formal_b,
            formalization_b=formal_a,
            problem_key=problem_slug,
            order_tag="ba",
        )
        record["order_ba"] = _order_record(result_ba)
        winner, preference, extra = resolve_pairwise(result_ab, result_ba, position_swap=True)
    else:
        winner, preference, extra = resolve_pairwise(result_ab, None, position_swap=False)

    record["winner"] = winner
    if preference:
        record["preference"] = preference
    record.update(extra)
    return record


class PairwiseJudgeAgent:
    """Blind LLM judge comparing two formalizations of the same informal statement."""

    def __init__(
        self,
        llm: LLM,
        prompts: Any,
        metadata_key: str = "pairwise_judge",
        user_template: str = "user_template",
        experiment_seed: int = 42,
        skip: bool = False,
        output_validator: LLMResponseValidator | None = None,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.metadata_key = metadata_key
        self.user_key = user_template
        self.experiment_seed = experiment_seed
        self.skip = skip
        self.output_validator = output_validator

    def compare(
        self,
        *,
        informal_statement: str,
        formalization_a: str,
        formalization_b: str,
        problem_key: str,
        order_tag: str = "ab",
    ) -> PairwiseResult:
        if self.skip:
            return PairwiseResult(winner=None, preference=None, reason="skipped", thoughts="", trace={})

        user_prompt = getattr(self.prompts, self.user_key).format(
            informal_statement=informal_statement,
            formalization_a=formalization_a,
            formalization_b=formalization_b,
        )
        seed = f"exp{self.experiment_seed}_{problem_key}_pairwise_{order_tag}"
        responses = self.llm.call(
            user_prompt=user_prompt,
            system_prompt=getattr(self.prompts, "system_template", None),
            n=1,
            base_seed=seed,
            json_required=True,
            log_context={"Agent": self.metadata_key, "Problem": problem_key, "Order": order_tag},
            output_validator=self.output_validator,
        )
        response: LLMResponse | None = responses[0] if responses else None
        if response is None or response.is_error:
            return PairwiseResult(
                winner=None,
                preference=None,
                reason="llm_error",
                thoughts=response.thoughts if response else "",
                trace=asdict(response) if response else {},
            )

        parsed = parse_pairwise_winner(
            response.json_data if isinstance(response.json_data, dict) else response.content
        )
        trace = asdict(response)
        trace["version"] = getattr(self.prompts, "version", "")
        trace["order_tag"] = order_tag
        if parsed is None:
            return PairwiseResult(
                winner=None,
                preference=None,
                reason="parse_error",
                thoughts=response.thoughts,
                trace=trace,
            )
        return PairwiseResult(
            winner=parsed.winner,
            preference=parsed.preference,
            reason=parsed.reason,
            thoughts=response.thoughts,
            trace=trace,
        )
