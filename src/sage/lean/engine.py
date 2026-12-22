from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from sage.lean.placeholders import (
    find_placeholders_in_source,
    has_declaration,
    has_substantive_lean,
    merge_placeholders,
    placeholders_from_lean_warnings,
)
from sage.lean.runner import (
    LeanExecutionResult,
    LeanRunner,
    parse_lean_diagnostics,
    sanitize_filename_suffix,
)
from sage.lean.schema import (
    ExecutionMeta,
    Failure,
    LeanDiagnostic,
    Outcome,
    Placeholder,
    VerificationResult,
)

_ERROR_SEVERITIES = frozenset({"error", "fatal"})


def is_error_diagnostic(d: LeanDiagnostic) -> bool:
    return d.severity in _ERROR_SEVERITIES


def resolve_outcome(
    *,
    failure: Failure | None,
    errors: list[LeanDiagnostic],
    placeholders: list[Placeholder],
) -> Outcome:
    if failure or errors:
        return "error"
    if placeholders:
        return "incomplete"
    return "success"


def build_verification_result(
    *,
    code: str,
    exec_result: LeanExecutionResult | None,
    diagnostics: list[LeanDiagnostic],
    placeholders: list[Placeholder],
    failure: Failure | None = None,
    raw_log: list[dict[str, Any]] | None = None,
    project_path: Path | None = None,
    temp_file: str | None = None,
) -> VerificationResult:
    errors = [d for d in diagnostics if is_error_diagnostic(d)]
    outcome = resolve_outcome(failure=failure, errors=errors, placeholders=placeholders)
    execution = None
    if project_path is not None:
        execution = ExecutionMeta(
            project_path=str(project_path),
            temp_file=temp_file,
            exit_code=exec_result.returncode if exec_result else None,
        )
    return VerificationResult(
        outcome=outcome,
        placeholders=placeholders,
        failure=failure,
        runtime=exec_result.runtime if exec_result else 0.0,
        code_used=code,
        diagnostics=diagnostics,
        raw_log=raw_log,
        execution=execution,
    )


def _check_project(project_path: Path) -> Failure | None:
    if not project_path.is_dir():
        return Failure(
            source="system",
            reason="lake_failure",
            message=f"Lean project directory not found: {project_path}",
        )
    if not (project_path / "lakefile.lean").exists() and not (project_path / "lakefile.toml").exists():
        return Failure(
            source="system",
            reason="lake_failure",
            message=f"No lakefile.lean or lakefile.toml in {project_path}",
        )
    return None


class LeanEngine:
    """Lean 4 compiler wrapper — verifies raw Lean source via `lake env lean --json`."""

    def __init__(
        self,
        project_path: str | Path,
        lake_cmd: str | Path = "lake",
        timeout: int = 300,
        save_raw_log: bool = False,
        require_declaration: bool = True,
    ):
        self.project_path = Path(project_path)
        self.timeout = timeout
        self.runner = LeanRunner(self.project_path, lake_cmd=lake_cmd, timeout=timeout)
        self.save_raw_log = save_raw_log
        self.require_declaration = require_declaration

    def verify_code(self, code: str, *, suffix: str = "") -> VerificationResult:
        try:
            return self._verify_code_inner(code, suffix=suffix)
        except Exception as exc:
            cleaned = code.strip()
            return build_verification_result(
                code=cleaned,
                exec_result=None,
                diagnostics=[],
                placeholders=find_placeholders_in_source(cleaned) if cleaned else [],
                failure=Failure(
                    source="system",
                    reason="crash",
                    message=f"Verifier internal error: {exc}",
                ),
            )

    def _verify_code_inner(self, code: str, *, suffix: str) -> VerificationResult:
        cleaned = code.strip()

        project_error = _check_project(self.project_path)
        if project_error:
            return build_verification_result(
                code=cleaned,
                exec_result=None,
                diagnostics=[],
                placeholders=[],
                failure=project_error,
            )

        if not cleaned or not has_substantive_lean(cleaned):
            return build_verification_result(
                code=cleaned,
                exec_result=None,
                diagnostics=[],
                placeholders=[],
                failure=Failure(
                    source="input",
                    reason="empty",
                    message="No substantive Lean code to verify (empty, whitespace, or comments only).",
                ),
            )

        if self.require_declaration and not has_declaration(cleaned):
            return build_verification_result(
                code=cleaned,
                exec_result=None,
                diagnostics=[],
                placeholders=find_placeholders_in_source(cleaned),
                failure=Failure(
                    source="input",
                    reason="missing_declaration",
                    message="No theorem/def/example/proof_wanted declaration found.",
                ),
            )

        unique = uuid.uuid4().hex[:8]
        safe_suffix = sanitize_filename_suffix(suffix)
        filename = f"Validation_{safe_suffix}_{unique}.lean"
        exec_result = self.runner.run_snippet(cleaned, filename=filename)
        raw_logs = LeanRunner.parse_json_lines(exec_result.stdout)
        diagnostics = parse_lean_diagnostics(raw_logs)
        errors = [d for d in diagnostics if is_error_diagnostic(d)]
        placeholders = merge_placeholders(
            find_placeholders_in_source(cleaned),
            placeholders_from_lean_warnings(raw_logs),
        )

        if exec_result.returncode is None and not errors:
            return build_verification_result(
                code=cleaned,
                exec_result=exec_result,
                diagnostics=diagnostics,
                placeholders=placeholders,
                failure=Failure(
                    source="system",
                    reason="timeout",
                    message=f"Verification timed out after {self.timeout} seconds.",
                ),
                raw_log=raw_logs if self.save_raw_log else None,
                project_path=self.project_path,
                temp_file=filename,
            )

        if exec_result.returncode not in (0, 1) and not errors and not exec_result.stdout.strip():
            return build_verification_result(
                code=cleaned,
                exec_result=exec_result,
                diagnostics=diagnostics,
                placeholders=placeholders,
                failure=Failure(
                    source="system",
                    reason="crash",
                    message=exec_result.stderr.strip() or "Unknown fatal system error",
                ),
                raw_log=[{"stderr": exec_result.stderr}] if self.save_raw_log else None,
                project_path=self.project_path,
                temp_file=filename,
            )

        return build_verification_result(
            code=cleaned,
            exec_result=exec_result,
            diagnostics=diagnostics,
            placeholders=placeholders,
            raw_log=raw_logs if self.save_raw_log else None,
            project_path=self.project_path,
            temp_file=filename,
        )
