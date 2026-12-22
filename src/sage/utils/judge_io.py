"""Read/write judge sidecar files next to sample JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def judge_sidecar_path(sample_path: Path, llm: str = "judge", *, tag: str = "") -> Path:
    label = f"{tag}_{llm}" if tag else llm
    return sample_path.with_name(f"{sample_path.stem}.judge_{label}.json")


def load_judge(
    sample_path: Path,
    payload: dict[str, Any] | None = None,
    *,
    llm: str = "judge",
    tag: str = "",
) -> dict[str, Any] | None:
    sidecar = judge_sidecar_path(sample_path, llm, tag=tag)
    if sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("judge"), dict):
            return data["judge"]
        if isinstance(data, dict) and ("judgements" in data or "fc_pass" in data):
            return data
        return None

    if payload is None:
        if not sample_path.is_file():
            return None
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
    judge = payload.get("judge") if isinstance(payload, dict) else None
    return judge if isinstance(judge, dict) else None


def write_judge_sidecar(
    sample_path: Path,
    judge: dict[str, Any],
    *,
    llm: str = "judge",
    tag: str = "",
    prompt: str = "",
    judge_summary: dict[str, Any] | None = None,
    trace: Any | None = None,
) -> Path:
    out = judge_sidecar_path(sample_path, llm, tag=tag)
    body: dict[str, Any] = {"judge": judge, "llm": llm}
    if tag:
        body["tag"] = tag
    if prompt:
        body["prompt"] = prompt
    if judge_summary is not None:
        body["judge_summary"] = judge_summary
    if trace is not None:
        body["trace"] = trace
    out.write_text(json.dumps(body, indent=2, default=str) + "\n", encoding="utf-8")
    return out
