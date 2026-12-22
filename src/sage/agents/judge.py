from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any

from sage.agents.abstract import TransformAgent
from sage.agents.result import StepResult
from sage.llm import LLM, LLMResponse
from sage.llm.validators import LLMResponseValidator
from sage.schemas.state import State
from sage.utils.judge import build_judge_summary, parse_judge


class JudgeAgent(TransformAgent[State]):
    """Goedel-SM multi-query semantic faithfulness judge (paper evaluation metric)."""

    def __init__(
        self,
        llm: LLM,
        prompts: Any,
        num_queries: int = 4,
        metadata_key: str = "judge_goedel",
        system_template: str | None = "system_template",
        user_template: str = "user_template",
        skip: bool = False,
        experiment_seed: int = 42,
        output_validator: LLMResponseValidator | None = None,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.num_queries = max(1, int(num_queries))
        self.metadata_key = metadata_key
        self.system_key = system_template
        self.user_key = user_template
        self.skip = skip
        self.experiment_seed = experiment_seed
        self.output_validator = output_validator

    def _resolve_system_prompt(self) -> str | None:
        if not self.system_key:
            return None
        return getattr(self.prompts, self.system_key, None)

    def _build_trace(self, response: LLMResponse, query_index: int) -> dict[str, Any]:
        trace = asdict(response)
        trace["version"] = getattr(self.prompts, "version", "")
        trace["query_index"] = query_index
        return trace

    def run(self, state: State, **kwargs: Any) -> StepResult[State]:
        if self.skip:
            return StepResult(state=state)

        new_state = copy.deepcopy(state)
        user_prompt = getattr(self.prompts, self.user_key).format(**new_state.to_dict())
        system_prompt = self._resolve_system_prompt()

        judgements: list[str | None] = []
        queries: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []

        for query_index in range(self.num_queries):
            seed_string = f"exp{self.experiment_seed}_{new_state.human_id}_judge_q{query_index}"
            responses = self.llm.call(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                n=1,
                log_context={
                    "Agent": self.metadata_key,
                    "Problem": new_state.human_id,
                    "Query": query_index,
                    "Seed": seed_string,
                },
                json_required=True,
                base_seed=seed_string,
                output_validator=self.output_validator,
            )
            response = responses[0] if responses else None
            if response is None:
                judgements.append(None)
                queries.append({"index": query_index, "thought": "", "judgement": None})
                continue

            traces.append(self._build_trace(response, query_index))
            parsed = None
            if not response.is_error:
                parsed = parse_judge(
                    response.json_data if isinstance(response.json_data, dict) else response.content
                )

            if parsed is None:
                judgements.append(None)
                queries.append({"index": query_index, "thought": "", "judgement": None})
            else:
                judgements.append(parsed.judgement)
                queries.append(
                    {
                        "index": query_index,
                        "thought": parsed.thought,
                        "judgement": parsed.judgement,
                    }
                )

        fc_pass = bool(judgements) and all(j == "Appropriate" for j in judgements)
        new_state.judge = {
            "judgements": judgements,
            "queries": queries,
            "fc_pass": fc_pass,
            "num_calls": self.num_queries,
        }
        new_state.judge_summary = build_judge_summary(
            compiles=bool(new_state.statement_verification.compiles),
            judgements=judgements,
            num_calls=self.num_queries,
        )
        new_state.traces[self.metadata_key] = traces
        return StepResult(state=new_state)
