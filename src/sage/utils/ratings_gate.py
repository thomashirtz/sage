"""Declarative semantic gate thresholds over rater dimension scores."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from omegaconf import OmegaConf

from sage.paths import CONFIG_PATH

if TYPE_CHECKING:
    from sage.schemas.state import State

logger = logging.getLogger(__name__)

_RATINGS_GATE_YAML = CONFIG_PATH / "fragments" / "ratings_condition.yaml"


class RatingsGate:
    """Min/max thresholds evaluated across statement_rating dimensions."""

    def __init__(self, rules: Sequence[Mapping[str, Any]]):
        self.rules: list[tuple[str, int | None, int | None]] = []
        for i, raw in enumerate(rules or ()):
            try:
                key = str(raw["key"])
            except (KeyError, TypeError) as exc:
                raise ValueError(f"ratings_gate[{i}] must have key") from exc
            min_v = raw.get("min", None)
            max_v = raw.get("max", None)
            if min_v is None and max_v is None:
                raise ValueError(f"ratings_gate[{i}] ({key}) needs min and/or max")
            self.rules.append(
                (
                    key,
                    int(min_v) if min_v is not None else None,
                    int(max_v) if max_v is not None else None,
                )
            )

    def evaluate(self, state: State) -> bool | None:
        """Return True/False when at least one rule was checked; None if vacuous."""
        rated = state.statement_rating or {}
        checked = 0
        for key, min_v, max_v in self.rules:
            score = self._score(rated, key, state=state)
            if score is None:
                continue
            checked += 1
            if min_v is not None and score < min_v:
                return False
            if max_v is not None and score > max_v:
                return False
        if checked == 0:
            return None
        return True

    def passes(self, state: State) -> bool:
        return self.evaluate(state) is True

    def failures(self, state: State) -> list[str]:
        rated = state.statement_rating or {}
        lines: list[str] = []
        for key, min_v, max_v in self.rules:
            score = self._score(rated, key, state=state)
            if score is None:
                continue
            needs: list[str] = []
            if min_v is not None and score < min_v:
                needs.append(f"need >= {min_v}")
            if max_v is not None and score > max_v:
                needs.append(f"need <= {max_v}")
            if needs:
                lines.append(f"- {key}: {score} ({', '.join(needs)})")
        return lines

    def _score(self, rated: dict[str, Any], key: str, *, state: State) -> int | float | None:
        val = rated.get(key)
        raw = val.get("score") if isinstance(val, dict) else val
        return self._coerce(raw, state=state, dimension=key)

    @staticmethod
    def _coerce(score: Any, *, state: State, dimension: str) -> int | float | None:
        if score is None:
            return None
        if isinstance(score, bool):
            logger.warning("Non-numeric rater score for %s on %s: %r", dimension, state.human_id, score)
            return None
        if isinstance(score, (int, float)):
            return score
        try:
            if isinstance(score, str) and "." in score.strip():
                return float(score.strip())
            return int(score)
        except (TypeError, ValueError):
            logger.warning("Non-numeric rater score for %s on %s: %r", dimension, state.human_id, score)
            return None


@lru_cache(maxsize=4)
def _load_ratings_gate_rules_cached(path_str: str) -> tuple[dict[str, Any], ...]:
    cfg = OmegaConf.load(path_str)
    rules = OmegaConf.to_container(cfg.ratings_gate, resolve=True)
    if not isinstance(rules, list):
        raise ValueError(f"{path_str}: ratings_gate must be a list")
    return tuple(dict(r) for r in rules)


def load_ratings_gate_rules(path: Path | None = None) -> list[dict[str, Any]]:
    return list(_load_ratings_gate_rules_cached(str(path or _RATINGS_GATE_YAML)))


def load_ratings_gate(path: Path | None = None) -> RatingsGate:
    return RatingsGate(load_ratings_gate_rules(path))
