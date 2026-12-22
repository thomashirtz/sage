from __future__ import annotations

import re

from sage.lean.schema import Placeholder

PLACEHOLDER_PATTERN = re.compile(r"\b(sorry|admit|axiom|proof_wanted)\b", re.IGNORECASE)
DECLARATION_PATTERN = re.compile(
    r"\b(theorem|lemma|def|example|instance|abbrev|structure|class|inductive|axiom|proof_wanted)\b",
    re.IGNORECASE,
)
AXIOM_DECLARATION_PATTERN = re.compile(r"\baxiom\s+[\w.]+\s*:", re.IGNORECASE)


def _strip_nested_block_comments(code: str) -> str:
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        if i + 1 < n and code[i : i + 2] == "/-":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if i + 1 < n and code[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif i + 1 < n and code[i : i + 2] == "-/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        out.append(code[i])
        i += 1
    return "".join(out)


def strip_lean_comments(code: str) -> str:
    code = _strip_nested_block_comments(code)
    return re.sub(r"--.*$", "", code, flags=re.MULTILINE)


def _scrub_comments_and_strings(code: str) -> tuple[str, list[tuple[int, int]]]:
    """Replace comments and string literals with spaces; map index -> (line, column)."""
    out: list[str] = []
    pos_map: list[tuple[int, int]] = []
    line, col = 1, 1
    i = 0
    n = len(code)
    state = "code"
    block_depth = 0

    while i < n:
        ch = code[i]

        if state == "code":
            if ch == "\n":
                out.append("\n")
                pos_map.append((line, col))
                line += 1
                col = 1
                i += 1
                continue
            if i + 1 < n and code[i : i + 2] == "--":
                while i < n and code[i] != "\n":
                    out.append(" ")
                    pos_map.append((line, col))
                    i += 1
                    col += 1
                continue
            if i + 1 < n and code[i : i + 2] == "/-":
                state = "block"
                block_depth = 1
                out.append(" ")
                pos_map.append((line, col))
                i += 2
                col += 2
                continue
            if ch == '"':
                state = "string"
                out.append(" ")
                pos_map.append((line, col))
                i += 1
                col += 1
                continue
            out.append(ch)
            pos_map.append((line, col))
            i += 1
            col += 1
            continue

        if state == "block":
            if ch == "\n":
                out.append("\n")
                pos_map.append((line, col))
                line += 1
                col = 1
                i += 1
                continue
            if i + 1 < n and code[i : i + 2] == "/-":
                block_depth += 1
                out.append(" ")
                pos_map.append((line, col))
                i += 2
                col += 2
                continue
            if i + 1 < n and code[i : i + 2] == "-/":
                block_depth -= 1
                out.append(" ")
                pos_map.append((line, col))
                i += 2
                col += 2
                if block_depth == 0:
                    state = "code"
                continue
            out.append(" ")
            pos_map.append((line, col))
            i += 1
            col += 1
            continue

        if state == "string":
            if ch == "\n":
                out.append("\n")
                pos_map.append((line, col))
                line += 1
                col = 1
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                pos_map.append((line, col))
                i += 2
                col += 2
                continue
            if ch == '"':
                out.append(" ")
                pos_map.append((line, col))
                i += 1
                col += 1
                state = "code"
                continue
            out.append(" ")
            pos_map.append((line, col))
            i += 1
            col += 1

    return "".join(out), pos_map


def _is_axiom_declaration(scrubbed: str, start: int) -> bool:
    return bool(AXIOM_DECLARATION_PATTERN.match(scrubbed, start))


def has_substantive_lean(code: str) -> bool:
    return bool(strip_lean_comments(code).strip())


def has_declaration(code: str) -> bool:
    return bool(DECLARATION_PATTERN.search(strip_lean_comments(code)))


def find_placeholders_in_source(code: str) -> list[Placeholder]:
    scrubbed, pos_map = _scrub_comments_and_strings(code)
    hits: list[Placeholder] = []
    for match in PLACEHOLDER_PATTERN.finditer(scrubbed):
        kind = match.group(1).lower()
        if kind == "axiom" and _is_axiom_declaration(scrubbed, match.start()):
            continue
        idx = match.start()
        if idx >= len(pos_map):
            continue
        line, column = pos_map[idx]
        hits.append(
            Placeholder(
                kind=kind,  # type: ignore[arg-type]
                line=line,
                column=column,
                text=match.group(1),
            )
        )
    return hits


def count_proof_placeholders(code: str) -> int:
    """Count sorry/admit/(non-decl) axiom/proof_wanted tokens outside comments and strings."""
    return len(find_placeholders_in_source(code))


def placeholders_from_lean_warnings(raw_logs: list[dict]) -> list[Placeholder]:
    hits: list[Placeholder] = []
    for diag in raw_logs:
        if diag.get("severity") != "warning" or diag.get("kind") != "hasSorry":
            continue
        pos = diag.get("pos") or {}
        hits.append(
            Placeholder(
                kind="sorry",
                line=pos.get("line", 0),
                column=pos.get("column", 0),
                text="sorry",
            )
        )
    return hits


def merge_placeholders(*groups: list[Placeholder]) -> list[Placeholder]:
    seen: set[tuple[str, int, int]] = set()
    merged: list[Placeholder] = []
    for group in groups:
        for ph in group:
            key = (ph.kind, ph.line, ph.column)
            if key in seen:
                continue
            seen.add(key)
            merged.append(ph)
    return sorted(merged, key=lambda p: (p.line, p.column))
