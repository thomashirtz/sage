"""Best-effort JSON extraction from free-form LLM output."""

from __future__ import annotations

import json
import re
from typing import Any

JSONValue = dict[str, Any] | list[Any]

_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+#-]*)[ \t]*\n?(.*?)(?:\n[ \t]*```|```|$)", re.DOTALL)
_DIMENSION_FRAGMENT_KEYS = frozenset({"score", "reason", "suggestion"})
_JSON_STRING_ESCAPES = frozenset('"\\/')


def _sanitize_json_like(text: str) -> str:
    """Repair LLM JSON that embeds unescaped LaTeX backslashes or raw control characters."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue
        if ch == '"':
            out.append(ch)
            in_string = False
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                break
            nxt = text[i + 1]
            if nxt in _JSON_STRING_ESCAPES:
                out.append(text[i : i + 2])
                i += 2
                continue
            if nxt == "u":
                hexpart = text[i + 2 : i + 6]
                if len(hexpart) == 4 and all(c in "0123456789abcdefABCDEF" for c in hexpart):
                    out.append(text[i : i + 6])
                    i += 6
                    continue
                out.append("\\\\")
                i += 1
                continue
            if nxt in "nrt":
                follow = text[i + 2] if i + 2 < n else ""
                if not follow.isalpha():
                    out.append(text[i : i + 2])
                    i += 2
                    continue
            out.append("\\\\")
            i += 1
            continue
        if ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _loads_container(text: str) -> JSONValue | None:
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        sanitized = _sanitize_json_like(text)
        if sanitized == text:
            return None
        try:
            parsed = json.loads(sanitized, strict=False)
        except (json.JSONDecodeError, ValueError):
            return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _is_dimension_fragment(obj: dict[str, Any]) -> bool:
    keys = set(obj.keys())
    return bool(keys) and keys <= _DIMENSION_FRAGMENT_KEYS and len(keys) < 4


def _brace_object_from(content: str, start: int) -> dict[str, Any] | None:
    if start < 0 or start >= len(content) or content[start] != "{":
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(content)):
        ch = content[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                parsed = _loads_container(content[start : i + 1])
                return parsed if isinstance(parsed, dict) else None
            if depth < 0:
                return None
    return None


def _all_parseable_dicts(content: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for start in (i for i, ch in enumerate(content) if ch == "{"):
        obj = _brace_object_from(content, start)
        if obj is not None:
            found.append(obj)
    return found


def _best_dict_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    indexed = list(enumerate(candidates))
    non_fragments = [pair for pair in indexed if not _is_dimension_fragment(pair[1])]
    if not non_fragments:
        return None
    _idx, best = max(non_fragments, key=lambda pair: (len(pair[1]), pair[0]))
    return best


def json_from_code_blocks(content: str) -> JSONValue | None:
    if not content:
        return None
    for match in reversed(list(_CODE_BLOCK_RE.finditer(content))):
        body = match.group(2)
        if not body or not body.strip():
            continue
        cleaned = body.strip("` \n\r\t")
        parsed = _loads_container(cleaned)
        if parsed is not None:
            return parsed
    return None


def json_from_text(content: str) -> dict[str, Any] | None:
    if not content:
        return None
    content = content.strip()
    if not content:
        return None
    whole = _loads_container(content)
    if isinstance(whole, dict):
        return whole
    return _best_dict_candidate(_all_parseable_dicts(content))


def _json_fence_failed_strict_parse(content: str) -> bool:
    if not content:
        return False
    for match in _CODE_BLOCK_RE.finditer(content):
        lang = (match.group(1) or "").lower()
        body = (match.group(2) or "").strip("` \n\r\t")
        if not body or lang not in {"", "json"} or body[0] not in "{[":
            continue
        if _loads_container(body) is None:
            return True
    return False


def extract_json(content: str) -> JSONValue | None:
    """Extract JSON from fenced blocks (last -> first), falling back to balanced text."""
    from_blocks = json_from_code_blocks(content)
    if from_blocks is not None:
        return from_blocks
    if _json_fence_failed_strict_parse(content):
        return None
    return json_from_text(content)


def json_fence_parse_diagnostic(content: str, *, context_chars: int = 80) -> str | None:
    if not content:
        return None
    for match in reversed(list(_CODE_BLOCK_RE.finditer(content))):
        body = match.group(2)
        if not body or not body.strip():
            continue
        cleaned = body.strip("` \n\r\t")
        try:
            json.loads(cleaned)
            return None
        except json.JSONDecodeError as exc:
            pos = exc.pos
            radius = max(1, context_chars // 2)
            start = max(0, pos - radius)
            end = min(len(cleaned), pos + radius)
            return f"{exc.msg} at char {pos} near: `{cleaned[start:end]}`"
    return None
