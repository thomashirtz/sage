from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from sage.agents.abstract import TransformAgent
from sage.agents.result import StepResult
from sage.lean.engine import LeanEngine
from sage.lean.schema import VerificationResult
from sage.paths import LEAN_PROJECT_PATH
from sage.schemas.state import State


class LeanVerifier(TransformAgent[State]):
    """Compiler verification agent that checks a Lean 4 statement on `State`."""

    def __init__(
        self,
        project_path: str | Path | None = None,
        lake_cmd: str | Path = "lake",
        timeout: int = 300,
        save_raw_log: bool = False,
        require_declaration: bool = True,
        target_field: str = "formal_statement",
        trace_key: str = "statement_verifier",
        verification_map_key: str | None = None,
    ) -> None:
        self.target_field = target_field
        self.trace_key = trace_key
        self.verification_map_key = verification_map_key
        self._engine = LeanEngine(
            project_path=project_path or LEAN_PROJECT_PATH,
            lake_cmd=lake_cmd,
            timeout=timeout,
            save_raw_log=save_raw_log,
            require_declaration=require_declaration,
        )

    def _apply(
        self,
        state: State,
        result: VerificationResult,
        *,
        trace_key: str,
        verification_map_key: str | None,
    ) -> None:
        summary = result.summary()
        if verification_map_key:
            state.statement_verification_map[verification_map_key] = summary
        else:
            state.statement_verification = summary
        state.traces = {**state.traces, trace_key: result.to_dict()}

    def run(
        self,
        state: State,
        target_field: str | None = None,
        trace_key: str | None = None,
        verification_map_key: str | None = None,
        suffix: str = "",
        **kwargs: Any,
    ) -> StepResult[State]:
        field = target_field or self.target_field
        key = trace_key or self.trace_key
        map_key = verification_map_key if verification_map_key is not None else self.verification_map_key
        new_state = copy.deepcopy(state)
        code = getattr(new_state, field, "").strip()
        unique_suffix = f"{new_state.problem_id}_{new_state.sample_id}_{suffix}"
        result = self._engine.verify_code(code, suffix=unique_suffix)
        self._apply(new_state, result, trace_key=key, verification_map_key=map_key)
        return StepResult(state=new_state)
