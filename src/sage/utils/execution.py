from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, TypeVar

T = TypeVar("T")


def run_labeled(items: Iterable[T], fn: Callable[[T], str], workers: int) -> dict[str, int]:
    """Run fn on each item concurrently; tally by the first token of each returned status line."""
    counts: dict[str, int] = {}
    todo = list(items)
    if not todo:
        return counts
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(fn, item) for item in todo]
        for future in as_completed(futures):
            message = str(future.result())
            print(message, flush=True)
            key = message.split(maxsplit=1)[0] if message else "fail"
            counts[key] = counts.get(key, 0) + 1
    return counts


def build_sample_tasks(
    problems: list[T],
    num_attempts: int,
    *,
    problem_first: bool = True,
) -> list[tuple[T, int]]:
    """Build (problem, sample_id) tasks for the worker pool."""
    tasks: list[tuple[T, int]] = []
    if problem_first:
        for problem in problems:
            for sample_id in range(num_attempts):
                tasks.append((problem, sample_id))
    else:
        for sample_id in range(num_attempts):
            for problem in problems:
                tasks.append((problem, sample_id))
    return tasks


def resolve_num_workers(num_workers: int | None, num_tasks: int) -> int:
    if num_workers is None:
        return max(num_tasks, 1)
    return num_workers


def resolve_threads_per_process(
    num_workers: int | None,
    num_processes: int,
    num_tasks: int,
) -> tuple[int, int]:
    processes = max(1, int(num_processes))
    budget = resolve_num_workers(num_workers, num_tasks)
    per_process = max(1, budget // processes)
    return per_process, per_process * processes


class ExecutionTimer:
    """Context manager measuring wall-clock duration in seconds."""

    def __init__(self) -> None:
        self.stats: dict[str, Any] = {}
        self._start_time: float = 0.0

    def __enter__(self) -> dict[str, Any]:
        self._start_time = time.perf_counter()
        return self.stats

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stats["duration_seconds"] = time.perf_counter() - self._start_time
