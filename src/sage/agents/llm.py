from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Literal, TypeVar

from sage.agents.abstract import TransformAgent
from sage.agents.result import Failure, FailureKind, StepResult
from sage.llm import LLM, LLMResponse
from sage.llm.validators import LLMResponseValidator, compose_validators, requires_json_keys

T = TypeVar("T")
Source = Literal["code", "content", "json", "thoughts"]
TargetField = str | Mapping[str, str]


class LLMAgent(TransformAgent[T]):
    """Generic LLM-backed state transformation agent configured via Hydra prompts."""

    def __init__(
        self,
        llm: LLM,
        prompts: Any,
        target_field: TargetField,
        source: Source,
        metadata_key: str,
        system_template: str | None = "system_template",
        user_template: str = "user_template",
        skip: bool = False,
        experiment_seed: int = 42,
        output_validator: LLMResponseValidator | None = None,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.target_field = target_field
        self.source = source
        self.metadata_key = metadata_key
        self.system_key = system_template
        self.user_key = user_template
        self.skip = skip
        self.experiment_seed = experiment_seed

        if isinstance(target_field, Mapping) and source == "json":
            key_validator = requires_json_keys(list(target_field.keys()))
            output_validator = (
                compose_validators(key_validator, output_validator)
                if output_validator is not None
                else key_validator
            )
        self.output_validator = output_validator

    def _resolve_system_prompt(self) -> str | None:
        if not self.system_key:
            return None
        return getattr(self.prompts, self.system_key, None)

    def _build_trace(self, response: LLMResponse) -> dict[str, Any]:
        trace = asdict(response)
        trace["version"] = getattr(self.prompts, "version", "")
        return trace

    def run(self, state: T, **kwargs: Any) -> StepResult[T]:
        if self.skip:
            return StepResult(state=state)

        prompt_fields = kwargs.get("prompt_fields") or {}
        format_fields = {**state.to_dict(), **prompt_fields}
        user_template = getattr(self.prompts, self.user_key)
        user_prompt = user_template.format(**format_fields)
        system_prompt = self._resolve_system_prompt()

        field_name = self.target_field if isinstance(self.target_field, str) else self.metadata_key
        if self.experiment_seed is not None:
            attempt = kwargs.get("attempt")
            attempt_suffix = f"_att{attempt}" if attempt is not None else ""
            seed_string = f"exp{self.experiment_seed}_{state.human_id}_{field_name}{attempt_suffix}"
        else:
            seed_string = None

        log_context = {
            "Agent": field_name,
            "Problem": getattr(state, "human_id", str(getattr(state, "problem_id", ""))),
            "Status": getattr(state, "status", "UNKNOWN"),
            "Seed": seed_string,
        }

        responses = self.llm.call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            n=1,
            log_context=log_context,
            code_required=(self.source == "code"),
            json_required=(self.source == "json"),
            base_seed=seed_string,
            output_validator=self.output_validator,
        )

        response = responses[0]
        new_state = copy.deepcopy(state)

        if response.is_error:
            new_state.traces[self.metadata_key] = self._build_trace(response)
            return StepResult(
                state=new_state,
                failure=Failure(
                    kind=FailureKind.LLM_EXHAUSTED,
                    message=response.metadata.get("error", "Unknown LLM error"),
                ),
            )

        if self.source == "code":
            value: Any = response.code or ""
        elif self.source == "content":
            value = response.content or ""
        elif self.source == "json":
            value = response.json_data or {}
        elif self.source == "thoughts":
            value = response.thoughts or ""
        else:
            raise NotImplementedError(f"Unknown source type: {self.source}")

        if isinstance(self.target_field, Mapping):
            if not isinstance(value, dict):
                raise ValueError(f"Expected dict for mapped target_field, got {type(value)}")
            for src_key, dst_key in self.target_field.items():
                val = value.get(src_key, "")
                if isinstance(val, str) and dst_key == "formal_statement" and "```" in val:
                    lines = [ln for ln in val.splitlines() if not ln.strip().startswith("```")]
                    val = "\n".join(lines).strip()
                setattr(new_state, dst_key, val)
        else:
            setattr(new_state, self.target_field, value)

        new_state.traces[self.metadata_key] = self._build_trace(response)
        return StepResult(state=new_state)
