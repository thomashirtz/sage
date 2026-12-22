from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sage.agents.abstract import TransformAgent
from sage.agents.result import StepResult
from sage.lean.schema import VerificationSummary
from sage.pipelines.formalize import CheckpointWriter, FormalizationPipeline
from sage.schemas.problem import MathProblem
from sage.schemas.state import State
from sage.utils.correction_context import CorrectionContext
from sage.utils.ratings_gate import RatingsGate


class _ScriptedAgent(TransformAgent[State]):
    def __init__(self, fn):
        self._fn = fn
        self.calls = 0

    def run(self, state: State, **kwargs: Any) -> StepResult[State]:
        self.calls += 1
        new_state = copy.deepcopy(state)
        self._fn(new_state, self.calls, kwargs)
        return StepResult(state=new_state)


def _make_state() -> State:
    return State.from_problem(
        MathProblem(id=1, name="demo", informal_statement="1+1=2", informal_proof="trivial"),
        sample_id=0,
    )


def _loop_cfg(*, max_rounds: int = 3, include_semantic_review: bool = True, rcv: bool = False):
    return SimpleNamespace(
        enabled=True,
        max_rounds=max_rounds,
        min_rounds=0,
        include_semantic_review=include_semantic_review,
        input_correction_in_corrector=True,
        corrector_history_limit=1,
        rater_correction_verify=SimpleNamespace(enabled=rcv, accept=True),
    )


def test_pipeline_corrects_and_passes_on_round_1(tmp_path: Path) -> None:
    def _verify(state: State, call: int, _: dict) -> None:
        ok = "fixed" in state.formal_statement
        state.statement_verification = VerificationSummary(
            outcome="incomplete" if ok else "error",
            compiles=ok,
            is_complete=False,
            report="ok" if ok else "compile error",
            code_used=state.formal_statement,
        )

    def _rate(state: State, call: int, _: dict) -> None:
        score = 4 if "fixed" in state.formal_statement else 2
        state.statement_rating = {
            "semantic_match": {"score": score, "reason": "check", "suggestion": "fix it"}
        }

    corrector = _ScriptedAgent(
        lambda s, c, kw: setattr(s, "formal_statement", "import Mathlib\ntheorem fixed : True := by sorry")
    )
    agents = {
        "proof_distiller": _ScriptedAgent(lambda s, c, kw: setattr(s, "distilled_proof", "domain")),
        "statement_preprocessor": _ScriptedAgent(lambda s, c, kw: setattr(s, "preprocessed_statement", "prep")),
        "statement_formalizer": _ScriptedAgent(
            lambda s, c, kw: setattr(s, "formal_statement", "import Mathlib\ntheorem draft : True := by sorry")
        ),
        "statement_formatter": _ScriptedAgent(lambda s, c, kw: None),
        "statement_verifier": _ScriptedAgent(_verify),
        "statement_rater": _ScriptedAgent(_rate),
        "statement_corrector": corrector,
    }

    pipeline = FormalizationPipeline(
        agents=agents,
        loop_cfg=_loop_cfg(max_rounds=3),
        writer=CheckpointWriter(tmp_path),
        correction_context=CorrectionContext([{"key": "semantic_match", "max": 4}]),
        ratings_gate=RatingsGate([{"key": "semantic_match", "min": 4}]),
    )
    final = pipeline.run_sample(_make_state())

    assert final.status == "completed"
    assert final.succeeded is True
    assert final.statement_acceptance.status == "passed"
    assert final.correction_retries == 1
    assert final.correction_exhausted is False
    assert corrector.calls == 1
    assert final.placeholder_count == 1
    assert (tmp_path / "data" / "001_demo" / "sample_00.json").is_file()
    assert (tmp_path / "data" / "001_demo" / "sample_00_statement.lean").is_file()


def test_pipeline_exhausts_budget_cleanly(tmp_path: Path) -> None:
    agents = {
        "proof_distiller": _ScriptedAgent(lambda s, c, kw: None),
        "statement_preprocessor": _ScriptedAgent(lambda s, c, kw: None),
        "statement_formalizer": _ScriptedAgent(
            lambda s, c, kw: setattr(s, "formal_statement", "import Mathlib\ntheorem bad : True := by sorry")
        ),
        "statement_formatter": _ScriptedAgent(lambda s, c, kw: None),
        "statement_verifier": _ScriptedAgent(
            lambda s, c, kw: setattr(
                s,
                "statement_verification",
                VerificationSummary(outcome="error", compiles=False, is_complete=False, report="err"),
            )
        ),
        "statement_rater": _ScriptedAgent(
            lambda s, c, kw: setattr(
                s, "statement_rating", {"semantic_match": {"score": 1, "reason": "wrong"}}
            )
        ),
        "statement_corrector": _ScriptedAgent(lambda s, c, kw: None),
    }

    pipeline = FormalizationPipeline(
        agents=agents,
        loop_cfg=_loop_cfg(max_rounds=2),
        writer=CheckpointWriter(tmp_path),
        correction_context=CorrectionContext([{"key": "semantic_match", "max": 4}]),
        ratings_gate=RatingsGate([{"key": "semantic_match", "min": 4}]),
    )
    final = pipeline.run_sample(_make_state())

    assert final.status == "completed"
    assert final.statement_acceptance.status == "failed"
    assert final.correction_retries == 2
    assert final.correction_exhausted is True
