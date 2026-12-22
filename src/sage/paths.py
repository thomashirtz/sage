"""Repository path resolution with environment variable overrides."""

from __future__ import annotations

import os
from pathlib import Path

REPOSITORY_PATH = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPOSITORY_PATH / "configs"
DATA_PATH = REPOSITORY_PATH / "data"
OUTPUT_DIRECTORY = Path(os.environ.get("SAGE_OUTPUT_DIR", REPOSITORY_PATH / "output"))
LEAN_PROJECT_PATH = Path(os.environ.get("SAGE_VERIFY_DIR", REPOSITORY_PATH / "verify"))
