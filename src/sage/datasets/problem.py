from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sage.paths import DATA_PATH, REPOSITORY_PATH
from sage.schemas.problem import MathProblem


class MathProblemDataset:
    """Dataset loader for JSON / JSONL informal math problem collections."""

    def __init__(
        self,
        file_path: str | Path,
        statement_key: str = "statement",
        proof_key: str = "proof",
        formal_key: str | None = None,
        name_key: str | None = "name",
        offset: int = 0,
        limit: int | None = None,
        selected_indices: list[int] | None = None,
        selected_indices_path: str | Path | None = None,
        data_root: str | Path | None = None,
    ) -> None:
        path = Path(file_path)
        if not path.is_absolute():
            if data_root is not None:
                path = Path(data_root) / file_path
            elif (REPOSITORY_PATH / file_path).exists():
                path = REPOSITORY_PATH / file_path
            elif (DATA_PATH / file_path).exists():
                path = DATA_PATH / file_path
            else:
                path = REPOSITORY_PATH / file_path
        self.path = path

        self.limit = limit
        self.offset = offset
        self.proof_key = proof_key
        self.statement_key = statement_key
        self.formal_key = formal_key
        self.name_key = name_key

        if selected_indices is not None and selected_indices_path is not None:
            raise ValueError("Pass selected_indices or selected_indices_path, not both")
        if selected_indices_path is not None:
            index_path = Path(selected_indices_path)
            if not index_path.is_absolute():
                index_path = Path.cwd() / index_path
            selected_indices = [int(i) for i in json.loads(index_path.read_text(encoding="utf-8"))]
        self.selected_indices = selected_indices

        with path.open("r", encoding="utf-8") as fh:
            if path.suffix.lower() == ".jsonl":
                self._raw_data: list[dict[str, Any]] = [json.loads(line) for line in fh if line.strip()]
            else:
                self._raw_data = json.load(fh)

        if self.selected_indices is not None:
            self._source_indices: list[int] | None = list(self.selected_indices)
            self._raw_data = [self._raw_data[i] for i in self._source_indices]
        else:
            self._source_indices = None
            end_index = offset + limit if limit is not None else None
            self._raw_data = self._raw_data[offset:end_index]

    def __len__(self) -> int:
        return len(self._raw_data)

    def __getitem__(self, idx: int) -> MathProblem:
        raw_entry = dict(self._raw_data[idx])
        statement = str(raw_entry.pop(self.statement_key, "") or "")
        proof = str(raw_entry.pop(self.proof_key, "") or "") if self.proof_key else ""
        formal_statement = str(raw_entry.pop(self.formal_key, "") or "") if self.formal_key else ""
        name = str(raw_entry.pop(self.name_key, "") or "") if self.name_key else ""
        problem_id = self._source_indices[idx] if self._source_indices is not None else self.offset + idx
        raw_entry["id"] = problem_id
        return MathProblem(
            id=problem_id,
            informal_statement=statement,
            informal_proof=proof,
            formal_statement=formal_statement,
            name=name,
            metadata=raw_entry,
        )
