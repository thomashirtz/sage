from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sage.lean.registry import categorize
from sage.lean.schema import LeanDiagnostic


def sanitize_filename_suffix(suffix: str) -> str:
    cleaned = re.sub(r"[^\w.-]", "_", suffix)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned[:80] or "snippet"


def diagnostic_text(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return "\n".join(str(x) for x in data)
    return str(data)


def parse_lean_diagnostics(raw_logs: list[dict[str, Any]]) -> list[LeanDiagnostic]:
    diagnostics: list[LeanDiagnostic] = []
    for diag in raw_logs:
        txt = diagnostic_text(diag.get("data", ""))
        sev = str(diag.get("severity", "error"))
        category, reason = None, ""
        if sev in ("error", "fatal"):
            category, reason = categorize(txt)
        pos = diag.get("pos") or {}
        diagnostics.append(
            LeanDiagnostic(
                line=pos.get("line", 0),
                column=pos.get("column", 0),
                severity=sev,
                text=txt,
                category=category,
                category_reason=reason,
                raw_data=diag,
            )
        )
    return diagnostics


@dataclass
class LeanExecutionResult:
    returncode: int | None
    stdout: str
    stderr: str
    runtime: float


class LeanRunner:
    def __init__(
        self,
        project_path: Path,
        lake_cmd: Path | str = "lake",
        timeout: int = 300,
    ):
        self.project_path = project_path
        self.lake_cmd = Path(lake_cmd).expanduser()
        self.timeout = timeout

    def run_snippet(self, code: str, *, filename: str) -> LeanExecutionResult:
        temp_path = self.project_path / filename
        start = time.time()
        try:
            temp_path.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [str(self.lake_cmd), "env", "lean", "--json", filename],
                cwd=self.project_path,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return LeanExecutionResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                runtime=time.time() - start,
            )
        except subprocess.TimeoutExpired as exc:
            return LeanExecutionResult(
                returncode=None,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                runtime=time.time() - start,
            )
        finally:
            if temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def parse_json_lines(stdout: str) -> list[dict[str, Any]]:
        logs: list[dict[str, Any]] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                logs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return logs
