"""Config fingerprinting and resume compatibility checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

_IGNORED = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "hf_model_id",
        "abbreviation",
        "full_name",
        "num_workers",
        "num_processes",
        "priority",
        "resume",
        "resume_dir",
        "skip_failed",
        "overwrite",
        "timeout",
        "max_retries",
        "project_path",
    }
)


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(k): _strip(v)
            for k, v in value.items()
            if k not in _IGNORED and k != "hydra"
        }
    if isinstance(value, (list, tuple)):
        return [_strip(item) for item in value]
    return value


def diff_keys(left: Any, right: Any) -> list[str]:
    """Return dotted config keys whose scientific settings differ."""

    def walk(a: Any, b: Any, prefix: str, out: list[str]) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                path = f"{prefix}.{key}" if prefix else key
                if key not in a or key not in b:
                    out.append(path)
                else:
                    walk(a[key], b[key], path, out)
            return
        if a != b:
            out.append(prefix or "<root>")

    diffs: list[str] = []
    walk(_strip(left), _strip(right), "", diffs)
    return diffs


def load_saved_config(path: Path) -> Any:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=False)


def read_json_status(path: Path, *, status_key: str = "status") -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "failed"}
    if not isinstance(body, dict):
        return {"status": "completed"}
    return {"status": str(body.get(status_key) or "completed")}
