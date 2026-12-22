from __future__ import annotations

from enum import Enum


class ErrorCategory(str, Enum):
    """Diagnostic severity buckets mapped from Lean compiler messages."""

    def __new__(cls, value: str, gravity: int):
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.gravity = gravity
        return obj

    SYNTAX = ("syntax", 100)
    ENVIRONMENT = ("environment", 90)
    TYPE = ("type", 80)
    TACTIC = ("tactic", 70)
    TERMINATION = ("termination", 65)


ERROR_PATTERNS: dict[ErrorCategory, list[str]] = {
    ErrorCategory.TACTIC: [
        "unsolved goals",
        "tactic 'rewrite' failed",
        "tactic 'apply' failed",
        "goals accomplished",
    ],
    ErrorCategory.ENVIRONMENT: [
        "unknown identifier",
        "unknown constant",
        "invalid 'import'",
        "could not find",
        "unknown namespace",
    ],
    ErrorCategory.TYPE: [
        "type mismatch",
        "failed to synthesize",
        "application type mismatch",
        "failed to infer",
    ],
    ErrorCategory.SYNTAX: [
        "unexpected token",
        "expected command",
        "unterminated comment",
        "not a command",
    ],
    ErrorCategory.TERMINATION: [
        "fail to show termination",
        "decreasing by",
    ],
}

_CATEGORIES_BY_GRAVITY = sorted(ErrorCategory, key=lambda c: c.gravity, reverse=True)


def parse_error_category(value: str | None) -> ErrorCategory | None:
    if not value:
        return None
    try:
        return ErrorCategory(value)
    except ValueError:
        return None


def categorize(text: str) -> tuple[ErrorCategory, str]:
    lowered = text.lower()
    for category in _CATEGORIES_BY_GRAVITY:
        for pattern in ERROR_PATTERNS.get(category, []):
            if pattern in lowered:
                return category, pattern
    return ErrorCategory.TYPE, "generic_type"
