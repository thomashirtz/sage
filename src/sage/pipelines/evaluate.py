"""Post-hoc paper evaluation & audit runner (Goedel-SM judge, witness leakage, pairwise A/B)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from sage.agents.pairwise_judge import aggregate_pairwise, compare_problem, list_problem_slugs
from sage.paths import CONFIG_PATH
from sage.schemas.state import State
from sage.utils.judge_io import judge_sidecar_path, write_judge_sidecar
from sage.utils.samples import find_sample_jsons, load_json, write_json


def _run_judge(cfg: DictConfig) -> dict[str, Any]:
    run_dir = Path(str(cfg.eval.run_dir)).resolve()
    samples = find_sample_jsons(run_dir, limit=int(cfg.eval.get("limit", 0)))
    agent = instantiate(cfg.agents.judge_goedel.instantiate)
    llm_tag = str(cfg.llm.judge.get("abbreviation", "judge"))
    overwrite = bool(cfg.eval.get("overwrite", False))
    workers = int(cfg.eval.get("num_workers", 4))

    def _score_one(path: Path) -> dict[str, Any]:
        sidecar = judge_sidecar_path(path, llm=llm_tag)
        if sidecar.is_file() and not overwrite:
            existing = load_json(sidecar)
            return existing.get("judge_summary") or {}
        state = State.from_dict(load_json(path))
        result = agent.run(state)
        write_judge_sidecar(
            path,
            result.state.judge,
            llm=llm_tag,
            prompt=str(OmegaConf.select(cfg, "agents.judge_goedel.prompts.version") or ""),
            judge_summary=result.state.judge_summary,
            trace=result.state.traces.get("judge_goedel"),
        )
        return result.state.judge_summary

    summaries: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in as_completed([pool.submit(_score_one, p) for p in samples]):
            summaries.append(fut.result())

    total = len(summaries)
    cc_count = sum(1 for s in summaries if s.get("cc"))
    fc_count = sum(1 for s in summaries if s.get("fc_pass"))
    pass_count = sum(1 for s in summaries if s.get("pass"))
    report = {
        "mode": "judge",
        "run_dir": str(run_dir),
        "n_samples": total,
        "cc": cc_count / total if total else 0.0,
        "fc_pass": fc_count / total if total else 0.0,
        "pass": pass_count / total if total else 0.0,
    }
    write_json(run_dir / f"eval_judge_{llm_tag}.json", report)
    return report


def _run_witness(cfg: DictConfig) -> dict[str, Any]:
    run_dir = Path(str(cfg.eval.run_dir)).resolve()
    samples = find_sample_jsons(run_dir, limit=int(cfg.eval.get("limit", 0)))
    agent = instantiate(cfg.agents.check_witness.instantiate)
    workers = int(cfg.eval.get("num_workers", 4))

    def _audit_one(path: Path) -> dict[str, Any]:
        state = State.from_dict(load_json(path))
        result = agent.run(state)
        out = {
            "sample": str(path.relative_to(run_dir)),
            "witness": result.state.witness,
            "failed": result.failure is not None,
        }
        write_json(path.with_name(f"{path.stem}.witness.json"), out)
        return out

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fut in as_completed([pool.submit(_audit_one, p) for p in samples]):
            rows.append(fut.result())

    total = len(rows)
    leaked = sum(1 for r in rows if (r.get("witness") or {}).get("leaked"))
    report = {
        "mode": "witness",
        "run_dir": str(run_dir),
        "n_samples": total,
        "leaked": leaked,
        "leakage_rate": leaked / total if total else 0.0,
    }
    write_json(run_dir / "eval_witness.json", report)
    return report


def _run_pairwise(cfg: DictConfig) -> dict[str, Any]:
    run_a = Path(str(cfg.eval.run_a)).resolve()
    run_b = Path(str(cfg.eval.run_b)).resolve()
    slugs = sorted(set(list_problem_slugs(run_a)) & set(list_problem_slugs(run_b)))
    limit = int(cfg.eval.get("limit", 0))
    if limit > 0:
        slugs = slugs[:limit]

    agent = instantiate(cfg.agents.pairwise_judge.instantiate)
    workers = int(cfg.eval.get("num_workers", 4))
    seed = int(cfg.eval.get("seed", 0))
    position_swap = bool(cfg.eval.get("position_swap", True))

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(
                compare_problem,
                agent,
                run_a,
                run_b,
                slug,
                seed=seed,
                position_swap=position_swap,
            )
            for slug in slugs
        ]
        for fut in as_completed(futures):
            rows.append(fut.result())

    rows.sort(key=lambda r: r.get("problem_slug", ""))
    summary = aggregate_pairwise(rows)
    out_dir = Path(str(cfg.eval.get("output_dir") or run_a / "pairwise_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"mode": "pairwise", "run_a": str(run_a), "run_b": str(run_b), "summary": summary, "results": rows}
    write_json(out_dir / "pairwise_results.json", report)
    return summary


def run_evaluation(cfg: DictConfig) -> dict[str, Any]:
    OmegaConf.resolve(cfg)
    mode = str(cfg.eval.mode).lower()
    if mode == "judge":
        return _run_judge(cfg)
    if mode == "witness":
        return _run_witness(cfg)
    if mode == "pairwise":
        return _run_pairwise(cfg)
    raise ValueError(f"Unknown eval.mode={mode!r}; expected 'judge', 'witness', or 'pairwise'")


@hydra.main(config_name="eval_judge", config_path=str(CONFIG_PATH), version_base=None)
def main(cfg: DictConfig) -> None:
    report = run_evaluation(cfg)
    print(report, flush=True)


if __name__ == "__main__":
    main()
