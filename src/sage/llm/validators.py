"""Output validators for LLM responses.

Each validator accepts an :class:`~sage.llm.LLMResponse` and raises ``ValueError``
on violation so :meth:`~sage.llm.LLM.call` retries with feedback.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from sage.llm.schema import LLMResponse

LLMResponseValidator = Callable[[LLMResponse], None]

_DIMENSION_FRAGMENT_KEYS = frozenset({"score", "reason", "suggestion", "label"})


def compose_validators(*validators: LLMResponseValidator) -> LLMResponseValidator:
    def validate(response: LLMResponse) -> None:
        for validator in validators:
            validator(response)

    return validate


def requires_json_keys(keys: Iterable[str]) -> LLMResponseValidator:
    required = tuple(keys)

    def validate(response: LLMResponse) -> None:
        data = response.json_data
        if not isinstance(data, dict):
            raise ValueError("JSON output must be a dict")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"JSON missing required keys: {missing}")

    return validate


def not_dimension_fragment() -> LLMResponseValidator:
    def validate(response: LLMResponse) -> None:
        data = response.json_data
        if not isinstance(data, dict):
            raise ValueError("JSON output must be a dict")
        keys = set(data.keys())
        if keys and keys <= _DIMENSION_FRAGMENT_KEYS:
            raise ValueError(
                f"JSON looks like a nested dimension fragment ({sorted(keys)}), "
                "not a full top-level object"
            )

    return validate


def analyzer_schema(
    min_nested: int = 0,
    min_flat: int = 0,
    *,
    require_justification: bool = True,
) -> LLMResponseValidator:
    """Structural check for multi-dimensional rater JSON responses."""

    def enough_shape(response: LLMResponse) -> None:
        data = response.json_data
        if not isinstance(data, dict):
            raise ValueError("JSON output must be a dict")
        n_nested = sum(1 for value in data.values() if isinstance(value, dict))
        n_flat = len(data) - n_nested
        if n_nested < min_nested or n_flat < min_flat:
            raise ValueError(
                f"JSON looks incomplete ({n_nested} nested, {n_flat} flat; "
                f"need >= {min_nested} nested and >= {min_flat} flat)"
            )

    def nested_justified(response: LLMResponse) -> None:
        data = response.json_data
        if not isinstance(data, dict):
            raise ValueError("JSON output must be a dict")
        for key, value in data.items():
            if not isinstance(value, dict):
                continue
            if not ({"reason", "evidence", "domain_reason"} & value.keys()):
                raise ValueError(
                    f"{key} must be a dict with reason, evidence, or domain_reason, "
                    f"got keys {sorted(value)}"
                )

    validators: list[LLMResponseValidator] = [not_dimension_fragment(), enough_shape]
    if require_justification:
        validators.append(nested_justified)
    return compose_validators(*validators)


def content_starts_with(prefix: str) -> LLMResponseValidator:
    def validate(response: LLMResponse) -> None:
        text = (response.content or "").lstrip()
        if not text.startswith(prefix):
            raise ValueError(f"Content must start with {prefix!r}, got: {text[:80]!r}")

    return validate


def requires_nonempty_content() -> LLMResponseValidator:
    def validate(response: LLMResponse) -> None:
        if not (response.content or "").strip():
            raise ValueError("Model content is empty")

    return validate


def _first_meaningful_lean_line(code: str) -> str | None:
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        return stripped
    return None


def requires_import_mathlib() -> LLMResponseValidator:
    """Require the first non-empty, non-comment Lean line to be ``import Mathlib``."""

    def validate(response: LLMResponse) -> None:
        code = (response.code or "").strip()
        if not code:
            raise ValueError("Lean output is empty")
        first_line = _first_meaningful_lean_line(code)
        if first_line is None:
            raise ValueError("Lean output has no non-empty lines")
        if first_line != "import Mathlib":
            raise ValueError(
                f"First non-empty Lean line must be `import Mathlib`, got: {first_line!r}"
            )

    return validate
