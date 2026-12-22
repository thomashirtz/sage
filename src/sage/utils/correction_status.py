"""Derive correction-loop retry metrics from correction history."""

from __future__ import annotations

from typing import Any


def correction_retries(history: list[dict[str, Any]]) -> int:
    return sum(
        1
        for entry in history
        if isinstance(entry, dict) and entry.get("corrector_ran")
    )


def correction_exhausted(history: list[dict[str, Any]]) -> bool:
    if not history:
        return False
    last = history[-1]
    if not isinstance(last, dict):
        return False
    return bool(last.get("needs_correction")) and not last.get("corrector_ran")
