from __future__ import annotations

from sage.lean.schema import VerificationResult, pick_primary_diagnostic

_MAX_LISTED_REMAINING_ERRORS = 5


def _code_context(code: str, line: int, *, radius: int = 2) -> list[str]:
    lines = code.splitlines()
    if not lines or line <= 0:
        return []
    out: list[str] = []
    for i in range(max(1, line - radius), min(len(lines), line + radius) + 1):
        prefix = ">>>" if i == line else "   "
        out.append(f"{prefix} {i:>3} | {lines[i - 1]}")
    return out


def format_verifier_briefing(result: VerificationResult, *, context_lines: int = 2) -> str:
    """Format de-cascaded compiler diagnostics for the corrector agent."""
    sections = [
        "## Verification",
        f"outcome: {result.outcome} | runtime: {result.runtime:.2f}s",
        f"compiles: {result.compiles} | is_complete: {result.is_complete}",
    ]

    if result.failure:
        sections += ["\n## Failure", f"[{result.failure.source}] {result.failure.message}"]
        if result.failure.source == "input":
            return "\n".join(sections)

    first_error = pick_primary_diagnostic(result.diagnostics)
    if first_error:
        cat = first_error.category.value if first_error.category else "error"
        sections += [
            f"\n## First error [{cat}]",
            f"Line {first_error.line}, col {first_error.column}: {first_error.text}",
            *_code_context(result.code_used, first_error.line, radius=context_lines),
        ]

    if result.placeholders:
        sections.append(f"\n## Placeholders ({len(result.placeholders)})")
        for ph in result.placeholders:
            sections.append(f"- L{ph.line}:{ph.column} `{ph.text}` ({ph.kind})")
            sections.extend(_code_context(result.code_used, ph.line, radius=1))
        if first_error:
            sections.append("Note: fix compile errors before replacing placeholders.")

    remaining = result.errors[1:]
    if remaining:
        shown = remaining[:_MAX_LISTED_REMAINING_ERRORS]
        hidden = len(remaining) - len(shown)
        sections.append(f"\n## Remaining errors ({len(remaining)})")
        for err in shown:
            label = err.category.value if err.category else "error"
            sections.append(f"- [{label}] L{err.line}:{err.column} {err.text.splitlines()[0]}")
        if hidden:
            sections.append(f"... and {hidden} more error(s)")

    return "\n".join(sections)
