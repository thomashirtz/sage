"""SAGE formalization pipeline: decomposed drafting + dual-signal semantic correction loop."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sage.agents.result import Failure, FailureKind
from sage.lean.placeholders import count_proof_placeholders
from sage.paths import CONFIG_PATH, OUTPUT_DIRECTORY
from sage.schemas.acceptance import AcceptanceStatus, StatementAcceptance
from sage.schemas.problem import MathProblem
from sage.schemas.state import State
from sage.utils.correction_context import CorrectionContext
from sage.utils.correction_status import correction_exhausted, correction_retries
from sage.utils.execution import build_sample_tasks, resolve_threads_per_process
from sage.utils.ratings_gate import RatingsGate
from sage.utils.run_config import diff_keys, load_saved_config, read_json_status

logger = logging.getLogger(__name__)

STATEMENT_CHAIN = (
    "proof_distiller",
    "statement_preprocessor",
    "statement_formalizer",
    "statement_formatter",
)
EVALUATION_CHAIN = (
    "statement_verifier",
    "statement_rater",
)
CORRECTOR_STEP = "statement_corrector"
RATER_CORRECTION_VERIFIER_STEP = "rater_correction_verifier"
JUDGE_STEP = "judge_goedel"
WITNESS_STEP = "check_witness"


class CheckpointWriter:
    """Thread-safe writer for per-sample JSON state and Lean statement artifacts."""

    def __init__(self, experiment_directory: Path, *, slim: bool = False) -> None:
        self.base_dir = experiment_directory
        self.slim = slim
        self._lock = threading.Lock()

    def save(self, state: State) -> None:
        sample_dir = self.base_dir / "data" / state.problem_slug
        sample_dir.mkdir(parents=True, exist_ok=True)

        json_path = sample_dir / f"sample_{state.sample_id:02d}.json"
        statement_path = sample_dir / f"sample_{state.sample_id:02d}_statement.lean"

        data = state.to_checkpoint_dict(slim=self.slim)
        payload = (
            json.dumps(data, default=str, separators=(",", ":"))
            if self.slim
            else json.dumps(data, indent=2, default=str)
        )

        with self._lock:
            json_path.write_text(payload, encoding="utf-8")
            if state.formal_statement and state.formal_statement.strip():
                statement_path.write_text(state.formal_statement, encoding="utf-8")


class FormalizationPipeline:
    """Orchestrates state-passing across drafting, verification/rating, correction, and audits."""

    def __init__(
        self,
        *,
        agents: dict[str, Any],
        loop_cfg: Any,
        writer: CheckpointWriter,
        correction_context: CorrectionContext,
        ratings_gate: RatingsGate,
        judge_enabled: bool = False,
        check_witness: bool = False,
        count_placeholders: bool = True,
    ) -> None:
        self.agents = agents
        self.loop_cfg = loop_cfg
        self.writer = writer
        self.correction_context = correction_context
        self.ratings_gate = ratings_gate
        self.judge_enabled = judge_enabled
        self.check_witness = check_witness
        self.count_placeholders = count_placeholders

    def run_sample(self, state: State) -> State:
        active_step = "init"
        try:
            loop_enabled = bool(self.loop_cfg.enabled)
            include_semantic_review = bool(getattr(self.loop_cfg, "include_semantic_review", True))
            state.statement_acceptance = StatementAcceptance.from_loop_cfg(
                enabled=loop_enabled,
                include_semantic_review=include_semantic_review,
            )

            # 1. Draft formal statement (decomposed 4-stage chain or monolithic baseline)
            for step in STATEMENT_CHAIN:
                active_step = step
                state = self._run_step(step, state)
                if state.status == "failed":
                    return self._finalize(state)
            state.initial_formal_statement = state.formal_statement

            # 2. Evaluate -> Gate -> Correct loop
            state = self._run_correction_loop(
                state,
                loop_enabled=loop_enabled,
                include_semantic_review=include_semantic_review,
            )
            if state.status == "failed":
                return self._finalize(state)

            if not (state.formal_statement or "").strip():
                state.status = "failed"
                state.last_failure = Failure(
                    kind=FailureKind.SYSTEM,
                    message="formal_statement is empty after statement correction loop",
                    step=active_step,
                )
                return self._finalize(state)

            # 3. Optional inline Goedel-SM judge
            if self.judge_enabled:
                active_step = JUDGE_STEP
                state = self._run_step(JUDGE_STEP, state)
                if state.status == "failed":
                    return self._finalize(state)

            state.status = "completed"
            return self._finalize(state)

        except Exception as exc:
            state.status = "failed"
            state.last_failure = Failure(
                kind=FailureKind.SYSTEM,
                message=f"{type(exc).__name__}: {exc}",
                step=active_step,
            )
            traceback.print_exc()
            return self._finalize(state)

    def _run_step(self, step_name: str, state: State, **kwargs: Any) -> State:
        result = self.agents[step_name].run(state, **kwargs)
        next_state = result.state
        if result.failure:
            failure = result.failure
            if not failure.step:
                failure = replace(failure, step=step_name)
            next_state.status = "failed"
            next_state.last_failure = failure
        else:
            next_state.status = step_name
            next_state.last_failure = None
        self.writer.save(next_state)
        return next_state

    def _run_correction_loop(
        self,
        state: State,
        *,
        loop_enabled: bool,
        include_semantic_review: bool,
    ) -> State:
        max_rounds = int(self.loop_cfg.max_rounds)
        min_rounds = max(0, int(getattr(self.loop_cfg, "min_rounds", 0)))
        rcv_enabled, accept_rater_correction = _loop_rcv_settings(self.loop_cfg)
        history_limit = max(0, int(getattr(self.loop_cfg, "corrector_history_limit", 1)))
        include_rater_correction = bool(
            getattr(self.loop_cfg, "input_correction_in_corrector", True)
        )

        round_index = 0
        while True:
            state.correction_round = round_index + 1
            statement_before = state.formal_statement

            for step in EVALUATION_CHAIN:
                state = self._run_step(step, state)
                if state.status == "failed":
                    return state
                if step == "statement_verifier":
                    _sync_formal_statement_verification_map(state)
                    state.statement_acceptance.syntax_ok = bool(state.statement_verification.compiles)
                    self.writer.save(state)

            state.statement_acceptance.syntax_ok = bool(state.statement_verification.compiles)
            state.statement_acceptance.semantic_ok = self.ratings_gate.evaluate(state)

            needs_correction = state.statement_acceptance.needs_correction()
            force_corrector = loop_enabled and not needs_correction and round_index < min_rounds

            if (not loop_enabled or not needs_correction) and not force_corrector:
                status: AcceptanceStatus = "passed" if loop_enabled else "disabled"
                self._commit_progress(
                    state,
                    {
                        "round": round_index,
                        **_history_eval_fields(state, needs_correction=False),
                        "correction_context": "",
                        "formal_statement_before": statement_before,
                        "formal_statement_after": None,
                        "corrector_ran": False,
                    },
                    acceptance_status=status,
                )
                return state

            if round_index > 0:
                _append_corrector_history_if_needed(state, round_index)

            if round_index >= max_rounds:
                briefing = self.correction_context.build(
                    state,
                    rater_correction_verify=rcv_enabled,
                    include_rater_correction=include_rater_correction,
                    include_semantic_review=include_semantic_review,
                    history_limit=history_limit,
                )
                _archive_round_traces(state, EVALUATION_CHAIN, round_index)
                self._commit_progress(
                    state,
                    {
                        "round": round_index,
                        **_history_eval_fields(state, needs_correction=True),
                        "correction_context": briefing,
                        "formal_statement_before": statement_before,
                        "formal_statement_after": None,
                        "corrector_ran": False,
                        "rater_correction_verified": False,
                        "rater_correction_accepted": False,
                    },
                    acceptance_status="failed",
                )
                return state

            round_steps = list(EVALUATION_CHAIN)
            rater_correction_verified = False
            rater_correction_accepted = False
            rater_correction_compiles = False

            # Optional pre-compilation shortcut for the rater's suggested repair draft
            if rcv_enabled and include_semantic_review:
                rated = state.statement_rating or {}
                state.rater_correction = str(rated.get("correction") or "")
                state = self._run_step(RATER_CORRECTION_VERIFIER_STEP, state)
                if state.status == "failed":
                    return state
                rater_correction_verified = True
                round_steps.append(RATER_CORRECTION_VERIFIER_STEP)

                rc_summary = state.statement_verification_map.get("rater_correction")
                rater_correction_compiles = bool(rc_summary and rc_summary.compiles)
                gate_ok = self.ratings_gate.evaluate(state) is True
                rater_correction_accepted = (
                    rater_correction_compiles
                    and gate_ok
                    and accept_rater_correction
                    and not force_corrector
                )

                if rater_correction_accepted:
                    state.formal_statement = state.rater_correction
                    _archive_round_traces(state, round_steps, round_index)
                    self._commit_progress(
                        state,
                        {
                            "round": round_index,
                            **_history_eval_fields(state, needs_correction=True),
                            "correction_context": "",
                            "formal_statement_before": statement_before,
                            "formal_statement_after": state.formal_statement,
                            "corrector_ran": False,
                            "rater_correction_verified": True,
                            "rater_correction_compiles": rater_correction_compiles,
                            "rater_correction_accepted": True,
                        },
                    )
                    round_index += 1
                    continue

            briefing = self.correction_context.build(
                state,
                rater_correction_verify=rater_correction_verified,
                include_rater_correction=include_rater_correction,
                include_semantic_review=include_semantic_review,
                history_limit=history_limit,
            )

            state = self._run_step(
                CORRECTOR_STEP,
                state,
                prompt_fields={"correction_context": briefing},
            )
            if state.status == "failed":
                return state

            entry: dict[str, Any] = {
                "round": round_index,
                **_history_eval_fields(state, needs_correction=not force_corrector),
                "forced": force_corrector,
                "correction_context": briefing,
                "formal_statement_before": statement_before,
                "formal_statement_after": state.formal_statement,
                "corrector_ran": True,
                "rater_correction_verified": rater_correction_verified,
                "rater_correction_accepted": rater_correction_accepted,
            }
            if rater_correction_verified:
                entry["rater_correction_compiles"] = rater_correction_compiles
            _archive_round_traces(state, round_steps + [CORRECTOR_STEP], round_index)
            self._commit_progress(state, entry)
            round_index += 1

    def _commit_progress(
        self,
        state: State,
        entry: dict[str, Any],
        *,
        acceptance_status: AcceptanceStatus | None = None,
    ) -> None:
        state.correction_history.append(entry)
        if acceptance_status is not None:
            state.statement_acceptance.settle(status=acceptance_status)
        state.correction_retries = correction_retries(state.correction_history)
        state.correction_exhausted = correction_exhausted(state.correction_history)
        self.writer.save(state)

    def _finalize(self, state: State) -> State:
        formal = (state.formal_statement or "").strip()
        if self.count_placeholders and formal:
            try:
                state.placeholder_count = count_proof_placeholders(formal)
            except Exception as exc:
                logger.warning("count_placeholders failed: %s", exc)

        witness_agent = self.agents.get(WITNESS_STEP) if self.check_witness else None
        if witness_agent is not None and formal:
            try:
                result = witness_agent.run(state)
                if not result.failure:
                    state.witness = result.state.witness or {}
                    if WITNESS_STEP in result.state.traces:
                        state.traces[WITNESS_STEP] = result.state.traces[WITNESS_STEP]
            except Exception as exc:
                logger.warning("check_witness failed: %s", exc)

        state.succeeded = state.status == "completed"
        self.writer.save(state)
        return state


def _loop_rcv_settings(loop_cfg: Any) -> tuple[bool, bool]:
    rcv = getattr(loop_cfg, "rater_correction_verify", None)
    if rcv is None:
        return False, True
    return bool(getattr(rcv, "enabled", False)), bool(getattr(rcv, "accept", True))


def _ratings_gate_from_loop_cfg(loop_cfg: Any) -> RatingsGate:
    raw = getattr(loop_cfg, "ratings_gate", None)
    if raw is None:
        raise ValueError("statement_correction_loop.ratings_gate is required")
    rules = OmegaConf.to_container(raw, resolve=True) if OmegaConf.is_config(raw) else raw
    if not isinstance(rules, list):
        raise ValueError("statement_correction_loop.ratings_gate must be a list")
    return RatingsGate(rules)


def _correction_context_from_cfg(cfg: DictConfig) -> CorrectionContext:
    raw = OmegaConf.select(cfg, "agents.statement_rater.prompts.dimensions")
    dims = OmegaConf.to_container(raw, resolve=True) if raw is not None else []
    if not isinstance(dims, list):
        raise ValueError("agents.statement_rater.prompts.dimensions must be a list")
    return CorrectionContext(dims)


def _sync_formal_statement_verification_map(state: State) -> None:
    summary = state.statement_verification
    if not (summary.code_used or "").strip():
        summary = replace(summary, code_used=state.formal_statement)
        state.statement_verification = summary
    state.statement_verification_map["formal_statement"] = summary


def _append_corrector_history_if_needed(state: State, round_index: int) -> None:
    if round_index <= 0 or not state.correction_history:
        return
    prev = state.correction_history[-1]
    if not prev.get("corrector_ran") or not prev.get("formal_statement_after"):
        return
    state.statement_verification_history.append(
        {
            "title": f"Round {prev['round']} corrector output",
            "code": prev["formal_statement_after"],
            "verification": state.statement_verification,
            "round": prev["round"],
        }
    )


def _archive_round_traces(state: State, steps: tuple[str, ...] | list[str], round_index: int) -> None:
    suffix = f"_r{round_index}"
    for step in steps:
        if step in state.traces:
            state.traces[f"{step}{suffix}"] = state.traces[step]


def _history_eval_fields(state: State, *, needs_correction: bool) -> dict[str, Any]:
    acc = state.statement_acceptance
    return {
        "syntax_ok": acc.syntax_ok,
        "semantic_ok": acc.semantic_ok,
        "semantic_match": state.semantic_match_score,
        "needs_correction": needs_correction,
    }


def _build_agents(cfg: DictConfig) -> dict[str, Any]:
    loop_cfg = cfg.runtime.statement_correction_loop
    rcv_enabled, _ = _loop_rcv_settings(loop_cfg)
    agent_keys = list(STATEMENT_CHAIN) + list(EVALUATION_CHAIN)
    if loop_cfg.enabled:
        agent_keys.append(CORRECTOR_STEP)
        if rcv_enabled:
            agent_keys.append(RATER_CORRECTION_VERIFIER_STEP)
    if bool(cfg.runtime.judge.enabled):
        agent_keys.append(JUDGE_STEP)
    if bool(cfg.runtime.get("check_witness", False)):
        agent_keys.append(WITNESS_STEP)
    return {key: instantiate(cfg.agents[key].instantiate) for key in agent_keys}


def _resume_directory(output_directory: Path, cfg: DictConfig, yaml_str: str) -> tuple[Path, bool]:
    resume = bool(cfg.runtime.get("resume", False))
    resume_dir = cfg.runtime.get("resume_dir")
    overwrite = bool(cfg.runtime.get("overwrite", False))
    new_cfg = OmegaConf.to_container(cfg, resolve=True)

    if not resume and not resume_dir:
        now = datetime.now().strftime("%y%m%d_%H%M%S")
        path = output_directory / f"ts={now}-{cfg.experiment.name}"
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.yaml").write_text(yaml_str, encoding="utf-8")
        return path, False

    if resume_dir:
        path = Path(str(resume_dir))
        if not path.is_absolute():
            path = output_directory / path
        candidates = [path]
    else:
        candidates = []
        if output_directory.is_dir():
            for child in sorted(output_directory.glob("ts=*")):
                saved = child / "config.yaml"
                if saved.is_file() and not diff_keys(load_saved_config(saved), new_cfg):
                    candidates.append(child)
        if not candidates:
            raise SystemExit(f"resume: no matching run under {output_directory}")
        if len(candidates) > 1:
            listed = "\n".join(f"  {item}" for item in candidates)
            raise SystemExit(f"resume: multiple matching runs; set runtime.resume_dir:\n{listed}")

    path = candidates[0]
    saved_path = path / "config.yaml"
    redo_completed = False
    if saved_path.is_file():
        diffs = diff_keys(load_saved_config(saved_path), new_cfg)
        if diffs and not overwrite:
            shown = "\n".join(f"  {item}" for item in diffs[:40])
            raise SystemExit(f"resume refused; config differs:\n{shown}")
        redo_completed = bool(diffs)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(yaml_str, encoding="utf-8")
    finished = path / "FINISHED"
    if finished.exists():
        finished.unlink()
    return path, redo_completed


def _run_shard(
    cfg: DictConfig,
    experiment_dir: str,
    shard_id: int,
    num_shards: int,
    threads: int,
    redo_completed: bool = False,
) -> None:
    writer = CheckpointWriter(
        Path(experiment_dir),
        slim=bool(cfg.runtime.get("output", {}).get("slim", False)),
    )
    loop_cfg = cfg.runtime.statement_correction_loop
    pipeline = FormalizationPipeline(
        agents=_build_agents(cfg),
        loop_cfg=loop_cfg,
        writer=writer,
        correction_context=_correction_context_from_cfg(cfg),
        ratings_gate=_ratings_gate_from_loop_cfg(loop_cfg),
        judge_enabled=bool(cfg.runtime.judge.enabled),
        check_witness=bool(cfg.runtime.get("check_witness", False)),
        count_placeholders=bool(cfg.runtime.get("count_placeholders", True)),
    )

    problem_first = bool(cfg.runtime.get("problem_first", True))
    tasks = build_sample_tasks(
        list(instantiate(cfg.dataset)),
        int(cfg.runtime.num_attempts),
        problem_first=problem_first,
    )
    my_tasks = tasks[shard_id::num_shards]
    resume = bool(cfg.runtime.get("resume", False)) or bool(cfg.runtime.get("resume_dir"))
    skip_failed = bool(cfg.runtime.get("skip_failed", False))

    def _worker(task: tuple[MathProblem, int]) -> None:
        item, sample_id = task
        state = State.from_problem(item, sample_id=sample_id)
        if resume:
            sample_path = writer.base_dir / "data" / state.problem_slug / f"sample_{state.sample_id:02d}.json"
            existing = read_json_status(sample_path)
            if existing is not None and not redo_completed:
                status = existing["status"]
                if status == "completed" or (status == "failed" and skip_failed):
                    print(f"[skip] {state.problem_slug} sample_{sample_id:02d} ({status})", flush=True)
                    return
        final = pipeline.run_sample(state)
        print(
            f"[done] {final.problem_slug} sample_{sample_id:02d} "
            f"status={final.status} compiles={final.statement_verification.compiles} "
            f"semantic_ok={final.statement_acceptance.semantic_ok}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = [executor.submit(_worker, task) for task in my_tasks]
        for future in as_completed(futures):
            future.result()


def run_pipeline(cfg: DictConfig) -> Path:
    OmegaConf.resolve(cfg)
    yaml_str = OmegaConf.to_yaml(cfg)

    output_directory = Path(cfg.output_folder) if cfg.output_folder else OUTPUT_DIRECTORY
    if cfg.experiment.folder:
        output_directory = output_directory / str(cfg.experiment.folder)
    experiment_directory, redo_completed = _resume_directory(output_directory, cfg, yaml_str)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    num_processes = int(cfg.runtime.get("num_processes", 1))
    threads, total_workers = resolve_threads_per_process(
        cfg.runtime.num_workers, num_processes, 1_000_000
    )
    print(
        f"Running SAGE -> {experiment_directory} "
        f"({num_processes} proc x {threads} threads = {total_workers} workers)",
        flush=True,
    )

    if num_processes <= 1:
        _run_shard(cfg, str(experiment_directory), 0, 1, threads, redo_completed)
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=num_processes, mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    _run_shard,
                    cfg,
                    str(experiment_directory),
                    i,
                    num_processes,
                    threads,
                    redo_completed,
                )
                for i in range(num_processes)
            ]
            for future in as_completed(futures):
                future.result()

    (experiment_directory / "FINISHED").touch()
    print(f"Finished: {experiment_directory}", flush=True)
    return experiment_directory


@hydra.main(config_name="sage", config_path=str(CONFIG_PATH), version_base=None)
def main(cfg: DictConfig) -> None:
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
