"""OpenAI-compatible LLM client for vLLM / LiteLLM endpoints."""

from __future__ import annotations

import copy
import hashlib
import logging
import time
from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import httpx
import tiktoken
from openai import APIError, OpenAI

from sage.llm.parse import extract_all_code_blocks, extract_thoughts, reasoning_of
from sage.llm.schema import AttemptRecord, GenerationAborted, LLMResponse
from sage.llm.validators import LLMResponseValidator
from sage.utils.cancel import is_cancelled
from sage.utils.execution import ExecutionTimer
from sage.utils.json_extract import extract_json, json_fence_parse_diagnostic

logger = logging.getLogger(__name__)

_REPEAT_MIN_TOTAL = 192
_REPEAT_MAX_UNIT = 256
_REPEAT_LONG_UNIT = 16
_REPEAT_LONG_COPIES = 6
_REPEAT_CHECK_EVERY = 64

_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    APIError,
    httpx.HTTPError,
    TimeoutError,
    ConnectionError,
)


def _as_plain(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def repeated_span(text: str) -> tuple[str, int] | None:
    """Detect degenerate repetition loops tiled onto the tail of generated text."""
    if len(text) < _REPEAT_MIN_TOTAL:
        return None
    tail = text[-(_REPEAT_MAX_UNIT * (_REPEAT_LONG_COPIES + 2)) :]
    n = len(tail)
    max_unit = min(_REPEAT_MAX_UNIT, n // 2)
    for period in range(1, max_unit + 1):
        if tail[-period:] != tail[-2 * period : -period]:
            continue
        unit = tail[-period:]
        copies = 2
        pos = n - 2 * period
        while pos >= period and tail[pos - period : pos] == unit:
            copies += 1
            pos -= period
        long_repeat = period >= _REPEAT_LONG_UNIT and copies >= _REPEAT_LONG_COPIES
        short_repeat = period < _REPEAT_LONG_UNIT and period * copies >= _REPEAT_MIN_TOTAL
        if long_repeat or short_repeat:
            return unit, copies
    return None


class LLM:
    """Thin, resilient wrapper over OpenAI-compatible chat completion servers."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.6,
        max_tokens: int = 16384,
        context_window_limit: int = 32768,
        reserved_output_tokens: int = 4096,
        token_safety_margin: int = 512,
        max_retries: int = 2,
        head_ratio: float = 0.7,
        hf_model_id: str | None = None,
        encoding_name: str = "o200k_base",
        timeout: int = 600,
        thought_required: bool = False,
        api_key: str | None = None,
        priority: int = 0,
        stream: bool = True,
        stop_on_repeat: bool = False,
        max_total_seconds: int | None = 1200,
        enable_thinking: bool = True,
        vllm_extensions: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        top_p: float | None = None,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_window_limit = context_window_limit
        self.reserved_output_tokens = reserved_output_tokens
        self.token_safety_margin = token_safety_margin
        self.max_retries = max_retries
        self.head_ratio = head_ratio
        self.thought_required = thought_required
        self.priority = int(priority)
        self.timeout = None if self.priority > 0 else timeout
        self.max_total_seconds = None if self.priority > 0 else max_total_seconds
        self.stream = stream
        self.stop_on_repeat = bool(stop_on_repeat)
        self.enable_thinking = enable_thinking
        self.vllm_extensions = vllm_extensions
        self.extra_body = dict(_as_plain(extra_body) or {})
        self.top_p = top_p

        self.client = OpenAI(base_url=base_url, api_key=api_key or "token-ignored")
        self.tokenizer, self.is_hf_tokenizer = self._init_tokenizer(hf_model_id, encoding_name)

    @staticmethod
    def _init_tokenizer(hf_model_id: str | None, encoding_name: str) -> tuple[Any, bool]:
        if hf_model_id:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(hf_model_id, local_files_only=True)
                return tok, True
            except Exception as exc:
                logger.info(
                    "Falling back to tiktoken (%s) because HF tokenizer %r could not be loaded: %s",
                    encoding_name,
                    hf_model_id,
                    exc,
                )
        return tiktoken.get_encoding(encoding_name), False

    def _uses_vllm_extensions(self) -> bool:
        if self.vllm_extensions is not None:
            return self.vllm_extensions
        host = self.base_url.lower()
        return "localhost" in host or "127.0.0.1" in host

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self.is_hf_tokenizer:
            return self.tokenizer.encode(text, add_special_tokens=False)
        return self.tokenizer.encode(text)

    def _decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens) if tokens else ""

    def _count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    @staticmethod
    def _generate_seed(seed_str: str) -> int:
        hex_digest = hashlib.md5(seed_str.encode("utf-8")).hexdigest()
        return int(hex_digest, 16) % (2**31 - 1)

    @staticmethod
    def _usage_to_dict(usage_obj: Any) -> dict[str, Any]:
        if usage_obj is None:
            return {}
        for attr in ("to_dict", "model_dump"):
            fn = getattr(usage_obj, attr, None)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    pass
        return {}

    def _stream_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        n: int,
        kwargs: dict[str, Any],
    ) -> Any:
        contents: dict[int, str] = defaultdict(str)
        reasonings: dict[int, str] = defaultdict(str)
        finish_reasons: dict[int, str | None] = {}
        chars_since_repeat_check: dict[int, int] = defaultdict(int)
        usage_obj: Any = None
        aborted_reason: str | None = None

        deadline = time.monotonic() + self.max_total_seconds if self.max_total_seconds else None
        request_timeout = httpx.Timeout(connect=10.0, read=None, write=None, pool=None)

        create_kwargs = dict(kwargs)
        if self._uses_vllm_extensions():
            create_kwargs["stream_options"] = {"include_usage": True}

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens,
            n=n,
            timeout=request_timeout,
            stream=True,
            **create_kwargs,
        )
        try:
            for chunk in stream:
                if is_cancelled():
                    aborted_reason = "cancelled"
                    break
                if getattr(chunk, "usage", None) is not None:
                    usage_obj = chunk.usage
                for ch in chunk.choices or []:
                    idx = ch.index
                    delta = ch.delta
                    piece = getattr(delta, "content", None)
                    if piece:
                        contents[idx] += piece
                        if self.stop_on_repeat:
                            chars_since_repeat_check[idx] += len(piece)
                    reasoning = reasoning_of(delta)
                    if reasoning:
                        reasonings[idx] += reasoning
                        if self.stop_on_repeat:
                            chars_since_repeat_check[idx] += len(reasoning)
                    if ch.finish_reason:
                        finish_reasons[idx] = ch.finish_reason
                if self.stop_on_repeat:
                    for idx, pending in chars_since_repeat_check.items():
                        if pending < _REPEAT_CHECK_EVERY:
                            continue
                        chars_since_repeat_check[idx] = 0
                        for blob in (contents[idx], reasonings[idx]):
                            found = repeated_span(blob)
                            if found is not None:
                                unit, copies = found
                                preview = unit if len(unit) <= 40 else unit[:40] + "…"
                                aborted_reason = f"repeated output: {preview!r} x{copies}"
                                break
                        if aborted_reason is not None:
                            break
                    if aborted_reason is not None:
                        break
                if deadline is not None and time.monotonic() > deadline:
                    aborted_reason = f"max_total_seconds={self.max_total_seconds}s exceeded"
                    break
        finally:
            stream.close()

        if aborted_reason is not None:
            if aborted_reason == "cancelled":
                raise GenerationAborted(aborted_reason)
            reason_tag = (
                "repeated_output"
                if aborted_reason.startswith("repeated output")
                else "max_total_seconds"
            )
            raise GenerationAborted(
                aborted_reason,
                partial_content=contents.get(0, ""),
                partial_thoughts=reasonings.get(0, ""),
                exhaustion_reason=reason_tag,
            )

        usage_dict = self._usage_to_dict(usage_obj)
        indices = set(contents) | set(reasonings) | set(finish_reasons)
        choices = []
        for idx in sorted(indices):
            rc = reasonings.get(idx) or None
            message = SimpleNamespace(
                content=contents.get(idx, ""),
                reasoning=rc,
                reasoning_content=rc,
            )
            choices.append(
                SimpleNamespace(
                    message=message,
                    finish_reason=finish_reasons.get(idx),
                    index=idx,
                )
            )
        return SimpleNamespace(
            choices=choices,
            usage=SimpleNamespace(to_dict=lambda d=usage_dict: d),
        )

    def _complete_once(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
        n: int,
        kwargs: dict[str, Any],
    ) -> Any:
        if self.stream:
            return self._stream_completion(
                messages=messages, max_tokens=max_tokens, n=n, kwargs=kwargs
            )
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens,
            n=n,
            timeout=self.timeout,
            stream=False,
            **kwargs,
        )

    def call(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        n: int = 1,
        log_context: dict[str, Any] | None = None,
        code_required: bool = False,
        json_required: bool = False,
        base_seed: str | None = None,
        priority: int | None = None,
        output_validator: LLMResponseValidator | None = None,
    ) -> list[LLMResponse]:
        """Generate up to ``n`` validated completions with retry and soft-failure reporting."""
        effective_priority = self.priority if priority is None else int(priority)
        system_tokens = self._count_tokens(system_prompt or "")
        if system_prompt and system_tokens > (self.context_window_limit - self.reserved_output_tokens):
            raise ValueError("System prompt alone exceeds context window budget.")

        user_budget = max(
            256,
            self.context_window_limit - self.reserved_output_tokens - self.token_safety_margin - system_tokens,
        )
        bounded_user_prompt, truncation_meta = self._truncate_user_prompt(user_prompt, user_budget)
        total_input_tokens = system_tokens + self._count_tokens(bounded_user_prompt)
        available_output_space = self.context_window_limit - total_input_tokens - self.token_safety_margin
        safe_max_tokens = max(256, min(self.max_tokens, available_output_space))

        base_req_context = {
            "system_prompt": system_prompt,
            "user_prompt": bounded_user_prompt,
            "input_tokens_actual": total_input_tokens,
            "max_tokens_sent": safe_max_tokens,
            "max_tokens_requested": self.max_tokens,
            "model": self.model,
            **truncation_meta,
        }

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": bounded_user_prompt})

        successful_responses: list[LLMResponse] = []
        attempts: list[AttemptRecord] = []
        remaining_n = n
        retry_count = 0
        validation_feedback: str | None = None

        call_timer = ExecutionTimer()
        with call_timer:
            while retry_count <= self.max_retries and remaining_n > 0:
                if is_cancelled():
                    raise GenerationAborted("cancelled")
                attempt_timer = ExecutionTimer()
                attempt_num = retry_count + 1
                seed_str: str | None = None
                messages_for_call = list(messages)
                if validation_feedback:
                    messages_for_call.append({"role": "user", "content": validation_feedback})

                try:
                    kwargs: dict[str, Any] = {}
                    seed_int: int | None = None
                    if base_seed is not None and self._uses_vllm_extensions():
                        seed_str = f"{base_seed}_retry_{retry_count}"
                        seed_int = self._generate_seed(seed_str)
                        kwargs["seed"] = seed_int

                    extra_body: dict[str, Any] = dict(self.extra_body)
                    if self._uses_vllm_extensions():
                        extra_body["priority"] = effective_priority
                        if self.enable_thinking:
                            chat_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
                            chat_kwargs["enable_thinking"] = True
                            extra_body["chat_template_kwargs"] = chat_kwargs
                    if extra_body:
                        kwargs["extra_body"] = extra_body
                    if self.top_p is not None:
                        kwargs["top_p"] = self.top_p

                    with attempt_timer:
                        response = self._complete_once(
                            messages=messages_for_call,
                            max_tokens=safe_max_tokens,
                            n=remaining_n,
                            kwargs=kwargs,
                        )

                    attempt_seconds = float(attempt_timer.stats.get("duration_seconds", 0.0))
                    req_context = {
                        **base_req_context,
                        "seed_str": seed_str,
                        "seed_int": seed_int,
                        "retry_count": retry_count,
                        "generation_time": attempt_seconds,
                    }

                    for choice in response.choices:
                        try:
                            parsed = self._process_choice(
                                choice,
                                response,
                                req_context,
                                code_required,
                                json_required,
                                output_validator,
                            )
                            successful_responses.append(parsed)
                            attempts.append(
                                AttemptRecord(
                                    attempt=attempt_num,
                                    outcome="success",
                                    duration_seconds=attempt_seconds,
                                    content=parsed.content,
                                    thoughts=parsed.thoughts,
                                    code=parsed.code,
                                    json_data=parsed.json_data,
                                    finish_reason=choice.finish_reason,
                                    seed_str=seed_str,
                                )
                            )
                        except ValueError as ve:
                            partial = self._parse_choice_partial(choice, json_required=json_required)
                            validation_feedback = (
                                "Your previous response failed validation and could not be used.\n"
                                f"Error: {ve}\n"
                                "Fix the issue and reply again."
                            )
                            attempts.append(
                                AttemptRecord(
                                    attempt=attempt_num,
                                    outcome="validation_failed",
                                    duration_seconds=attempt_seconds,
                                    error_type="Validation/Parsing",
                                    error_message=str(ve),
                                    raw_content=partial["raw_content"],
                                    content=partial["content"],
                                    thoughts=partial["thoughts"],
                                    code=partial["code"],
                                    json_data=partial["json_data"],
                                    finish_reason=partial["finish_reason"],
                                    seed_str=seed_str,
                                )
                            )
                            logger.warning(
                                "[Validation Failed] model=%s attempt=%d/%d reason=%s",
                                self.model,
                                attempt_num,
                                self.max_retries + 1,
                                ve,
                            )

                    remaining_n = n - len(successful_responses)
                    if remaining_n <= 0:
                        break
                    retry_count += 1

                except GenerationAborted as exc:
                    if "cancelled" in str(exc).lower():
                        raise
                    attempt_seconds = float(attempt_timer.stats.get("duration_seconds", 0.0))
                    raw_partial = exc.partial_content or ""
                    partial_thoughts = exc.partial_thoughts or ""
                    extracted_content = raw_partial
                    if raw_partial and not partial_thoughts:
                        partial_thoughts, extracted_content = extract_thoughts(raw_partial)
                    attempts.append(
                        AttemptRecord(
                            attempt=attempt_num,
                            outcome="http_error",
                            duration_seconds=attempt_seconds,
                            error_type="GenerationAborted",
                            error_message=str(exc),
                            raw_content=raw_partial,
                            content=extracted_content,
                            thoughts=partial_thoughts,
                            seed_str=seed_str,
                        )
                    )
                    retry_count += 1
                    if retry_count > self.max_retries:
                        total_seconds = float(call_timer.stats.get("duration_seconds", 0.0))
                        err_resp = self._handle_error(
                            exc, retry_count, attempts, log_context, total_generation_time=total_seconds
                        )
                        successful_responses.extend([copy.deepcopy(err_resp) for _ in range(remaining_n)])
                        return successful_responses

                except _RETRYABLE_ERRORS as exc:
                    attempt_seconds = float(attempt_timer.stats.get("duration_seconds", 0.0))
                    attempts.append(
                        AttemptRecord(
                            attempt=attempt_num,
                            outcome="http_error",
                            duration_seconds=attempt_seconds,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            seed_str=seed_str,
                        )
                    )
                    logger.warning(
                        "[LLM Error] model=%s attempt=%d/%d error=%s: %s",
                        self.model,
                        attempt_num,
                        self.max_retries + 1,
                        type(exc).__name__,
                        exc,
                    )
                    retry_count += 1
                    if retry_count > self.max_retries:
                        total_seconds = float(call_timer.stats.get("duration_seconds", 0.0))
                        err_resp = self._handle_error(
                            exc, retry_count, attempts, log_context, total_generation_time=total_seconds
                        )
                        successful_responses.extend([copy.deepcopy(err_resp) for _ in range(remaining_n)])
                        return successful_responses
                    self._maybe_backoff_rate_limit(exc, retry_count)

        total_seconds = float(call_timer.stats.get("duration_seconds", 0.0))
        shared_attempts = copy.deepcopy(attempts)
        for resp in successful_responses:
            resp.attempts = shared_attempts
            resp.metadata["total_generation_time"] = total_seconds

        if remaining_n > 0:
            err_resp = self._handle_error(
                f"Max retries reached. {remaining_n} outputs failed validation.",
                retry_count,
                attempts,
                log_context,
                total_generation_time=total_seconds,
            )
            successful_responses.extend([copy.deepcopy(err_resp) for _ in range(remaining_n)])

        return successful_responses

    def _process_choice(
        self,
        choice: Any,
        raw_response: Any,
        ctx: dict[str, Any],
        code_required: bool,
        json_required: bool,
        output_validator: LLMResponseValidator | None = None,
    ) -> LLMResponse:
        if getattr(choice, "finish_reason", None) == "length":
            raise ValueError(
                "Generation hit max_tokens (finish_reason=length); output may be truncated."
            )

        message = choice.message
        raw_content = message.content or ""
        thoughts, clean_content = extract_thoughts(raw_content, message)

        if self.thought_required:
            if not thoughts.strip():
                raise ValueError("Thought required but not found in completion.")
            if not clean_content.strip():
                raise ValueError("Model emitted thoughts without final content.")

        code_blocks = extract_all_code_blocks(clean_content)
        blocks_dict: dict[str, list[str]] = defaultdict(list)
        for tag, code in code_blocks:
            blocks_dict[tag].append(code)
        main_code = code_blocks[-1][1] if code_blocks else ""

        if code_required and not main_code.strip():
            raise ValueError("Model output did not contain any valid fenced code block.")

        json_data = None
        if json_required:
            json_data = extract_json(clean_content)
            if json_data is None:
                diagnostic = json_fence_parse_diagnostic(clean_content)
                raise ValueError(diagnostic or "Model output did not contain valid JSON.")

        metadata = {
            **ctx,
            "finish_reason": choice.finish_reason,
            "choice_index": getattr(choice, "index", 0),
            "usage": self._usage_to_dict(getattr(raw_response, "usage", None)),
        }
        response = LLMResponse(
            content=clean_content,
            thoughts=thoughts,
            code=main_code,
            json_data=json_data,
            all_code_blocks=dict(blocks_dict),
            metadata=metadata,
        )
        if output_validator is not None:
            output_validator(response)
        return response

    def _parse_choice_partial(self, choice: Any, *, json_required: bool) -> dict[str, Any]:
        message = choice.message
        raw_content = (message.content or "").strip()
        thoughts, clean_content = extract_thoughts(raw_content, message)
        code_blocks = extract_all_code_blocks(clean_content)
        main_code = code_blocks[-1][1] if code_blocks else ""
        json_data = extract_json(clean_content) if json_required else None
        return {
            "raw_content": raw_content,
            "content": clean_content,
            "thoughts": thoughts,
            "code": main_code,
            "json_data": json_data,
            "finish_reason": choice.finish_reason,
        }

    def _truncate_user_prompt(self, user_prompt: str, budget: int) -> tuple[str, dict[str, Any]]:
        tokens = self._encode(user_prompt)
        original_count = len(tokens)
        if original_count <= budget:
            return user_prompt, {"prompt_truncated": False, "original_tokens": original_count}

        marker = "\n\n[... INTERIOR TRUNCATED ...]\n\n"
        marker_tokens = self._encode(marker)
        fill_budget = max(0, budget - len(marker_tokens))
        head_size = int(fill_budget * self.head_ratio)
        tail_size = fill_budget - head_size
        truncated_tokens = tokens[:head_size] + marker_tokens + tokens[-tail_size:]
        return self._decode(truncated_tokens), {
            "prompt_truncated": True,
            "original_token_count": original_count,
            "truncated_token_count": len(truncated_tokens),
        }

    @staticmethod
    def _maybe_backoff_rate_limit(error: BaseException, retry_count: int) -> None:
        status = getattr(error, "status_code", None)
        body = str(error).lower()
        if status != 429 and "429" not in body and "rate_limit" not in body and "rate limit" not in body:
            return
        wait = min(2.0 * retry_count, 30.0)
        time.sleep(wait)

    def _handle_error(
        self,
        error: Exception | str,
        retry_count: int,
        attempts: list[AttemptRecord],
        log_context: dict[str, Any] | None = None,
        *,
        total_generation_time: float | None = None,
    ) -> LLMResponse:
        error_text = str(error)
        exhausted = AttemptRecord(
            attempt=len(attempts) + 1,
            outcome="exhausted",
            duration_seconds=0.0,
            error_message=error_text,
        )
        meta: dict[str, Any] = {
            "error": error_text,
            "status": "failed",
            "retry_count": retry_count,
        }
        if total_generation_time is not None:
            meta["total_generation_time"] = total_generation_time
        if log_context:
            meta.update(log_context)
        return LLMResponse(
            content=f"ERROR_LLM_FAILURE: {error_text}",
            thoughts=f"Request failed after {retry_count} retries.",
            metadata=meta,
            is_error=True,
            attempts=copy.deepcopy(attempts + [exhausted]),
        )
