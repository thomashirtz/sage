"""Sample JSON discovery and payload accessors for post-hoc evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SAMPLE_JSON_RE = re.compile(r"^sample_\d+\.json$")


def is_sample_json(path: Path) -> bool:
    return _SAMPLE_JSON_RE.match(path.name) is not None


def find_sample_jsons(run_dir: Path, limit: int = 0) -> list[Path]:
    data_dir = run_dir / "data"
    if not data_dir.is_dir():
        return []
    paths = sorted(p for p in data_dir.glob("*/sample_*.json") if is_sample_json(p))
    return paths[:limit] if limit > 0 else paths


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def compiles(payload: dict[str, Any]) -> bool:
    ver = payload.get("statement_verification")
    return bool(ver.get("compiles")) if isinstance(ver, dict) else False


def informal_text(payload: dict[str, Any]) -> str:
    for key in ("original_informal_statement", "informal_statement"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def formal_text(payload: dict[str, Any]) -> str:
    val = payload.get("formal_statement")
    return val.strip() if isinstance(val, str) else ""
