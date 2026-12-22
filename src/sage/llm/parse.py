"""Parse model completions into thoughts, clean content, and fenced code blocks."""

from __future__ import annotations

import re
from typing import Any


def reasoning_of(obj: Any) -> str | None:
    """Read reasoning text from an OpenAI delta or message across vLLM versions."""
    return getattr(obj, "reasoning", None) or getattr(obj, "reasoning_content", None)


def extract_thoughts(raw_content: str, message: Any = None) -> tuple[str, str]:
    """Separate chain-of-thought reasoning from final content."""
    thought = reasoning_of(message) or "" if message is not None else ""
    if thought:
        return thought, raw_content

    for close_tag in ("</think>", "</thought>"):
        if close_tag in raw_content:
            before_close, content = raw_content.split(close_tag, 1)
            open_tag = close_tag.replace("</", "<")
            if open_tag in before_close:
                _, inner = before_close.split(open_tag, 1)
                thought = f"{open_tag}\n{inner.strip()}\n{close_tag}"
            else:
                thought = f"{before_close.strip()}\n{close_tag}"
            return thought, content.strip()

    return "", raw_content


def extract_all_code_blocks(content: str) -> list[tuple[str, str]]:
    """Extract all Markdown fenced code blocks as (language, code) pairs."""
    pattern = r"```([a-zA-Z0-9_+#-]*)[ \t]*\n?(.*?)(?:\n[ \t]*```|```|$)"
    blocks: list[tuple[str, str]] = []
    for match in re.finditer(pattern, content, re.DOTALL):
        lang = match.group(1).lower() if match.group(1) else "none"
        code = match.group(2)
        if code.strip():
            blocks.append((lang, code))
    return blocks
