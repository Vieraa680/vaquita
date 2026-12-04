from collections.abc import Callable
import json
import os
import re
import time
from typing import Any

import requests

from vaquita.core.providers import (
    BaseLLMProvider,
    LLMResponse,
    Message,
    ProviderAuthError,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_MAX_RETRY_AFTER_SECONDS = 12.0
_RETRY_AFTER_BODY_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b", re.IGNORECASE)


def _parse_tool_calls(raw_calls: list[dict[str, Any]]) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []
    for i, raw_call in enumerate(raw_calls):
        function_data = raw_call.get("function", {})
        call_name = str(function_data.get("name", ""))
        raw_arguments = function_data.get("arguments", "{}")
        parse_error: str | None = None
        if isinstance(raw_arguments, str):
            try:
                parsed = json.loads(raw_arguments)
                if isinstance(parsed, dict):
                    arguments = parsed
                else:
                    arguments = {}
                    parse_error = "Tool arguments must be a JSON object."
            except ValueError as exc:
                arguments = {}
                parse_error = f"Malformed JSON arguments: {exc}"
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            arguments = {}
            parse_error = "Tool arguments must be a JSON object."

        tool_calls.append(
            ToolCall(
                name=call_name,
                arguments=arguments,
                call_id=raw_call.get("id") or f"call_{i}",
                parse_error=parse_error,
            )
        )
    return tool_calls


def _parse_usage(raw_usage: Any) -> TokenUsage | None:
    if not isinstance(raw_usage, dict):
        return None
    try:
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    except (TypeError, ValueError):
        return None
    if prompt_tokens == 0 and completion_tokens == 0 and total_tokens == 0:
        return None
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _resolve_float_env(env_name: str, default: float | None) -> float | None:
    raw = os.getenv(env_name)
    return float(raw) if raw else default


class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "qwen/qwen3.8-27b",
        timeout: float = 30.0,
        max_tokens: int = 800,
        temperature: float = 0.3,
        top_p: float | None = None,
        min_p: float | None = None,
        repeat_penalty: float | None = None,
        require_api_key: bool = True,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: requests.Session | None = None,
        include_stream_options: bool = True,
    ) -> None:
        resolved_key = api_key if api_key is not None else (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or "")
        if require_api_key and not resolved_key:
            raise ProviderAuthError("API key for OpenAI-compatible provider is not set.")

        self.api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        env_tokens = os.getenv("VAQUITA_MAX_TOKENS")
        self.max_tokens = int(env_tokens) if env_tokens else max_tokens
        env_temp = os.getenv("VAQUITA_TEMPERATURE")
        self.temperature = float(env_temp) if env_temp else temperature
        self.top_p = _resolve_float_env("VAQUITA_TOP_P", top_p)
        self.min_p = _resolve_float_env("VAQUITA_MIN_P", min_p)
        self.repeat_penalty = _resolve_float_env("VAQUITA_REPEAT_PENALTY", repeat_penalty)
        env_retries = os.getenv("VAQUITA_MAX_RETRIES")
        self.max_retries = max(0, int(env_retries) if env_retries else max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._sleep_fn = sleep_fn
        self._session = session or requests.Session()
        self._include_stream_options = include_stream_options

    def close(self) -> None:
        self._session.close()

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        payload_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role in ("model", "assistant"):
                entry: dict[str, Any] = {"role": "assistant"}
                if msg.content:
                    entry["content"] = msg.content
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.call_id or f"call_{i}",
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for i, tc in enumerate(msg.tool_calls)
                    ]
                payload_messages.append(entry)
            elif msg.role == "tool":
                payload_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_0",
                        "content": msg.content or "",
                    }
                )
            else:
                payload_messages.append(
                    {
                        "role": msg.role,
                        "content": msg.content or "",
                    }
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.min_p is not None:
            payload["min_p"] = self.min_p
        if self.repeat_penalty is not None:
            payload["repeat_penalty"] = self.repeat_penalty
        if stream:
            payload["stream"] = True
            if self._include_stream_options:
                payload["stream_options"] = {"include_usage": True}

        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        return payload

    def _raise_for_status(self, response: requests.Response) -> None:
        if response.status_code in (401, 403):
            raise ProviderAuthError(
                f"Authentication failed ({response.status_code}): {response.text}"
            )
        if response.status_code >= 400:
            error_msg = response.text
            try:
                err_json = response.json()
                if isinstance(err_json, dict) and "error" in err_json:
                    err_obj = err_json["error"]
                    if isinstance(err_obj, dict) and "message" in err_obj:
                        error_msg = str(err_obj["message"])
            except ValueError:
                pass
            raise ProviderError(f"API error ({response.status_code}): {error_msg}")

    def _retry_delay(self, attempt: int, response: requests.Response | None = None) -> float:
        if response is not None:
            raw_retry_after = response.headers.get("Retry-After") if hasattr(response, "headers") else None
            if isinstance(raw_retry_after, str):
                try:
                    parsed = float(raw_retry_after.strip())
                    if parsed >= 0.0:
                        return min(_MAX_RETRY_AFTER_SECONDS, parsed)
                except ValueError:
                    pass
            body_text = getattr(response, "text", None)
            if isinstance(body_text, str):
                match = _RETRY_AFTER_BODY_RE.search(body_text)
                if match:
                    amount = float(match.group(1))
                    unit = match.group(2).lower()
                    seconds = (amount / 1000.0) if unit == "ms" else amount
                    return min(_MAX_RETRY_AFTER_SECONDS, seconds + 0.25)
        return float(self.retry_backoff_seconds * (2**attempt))

    def _post_with_retry(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        stream: bool,
    ) -> requests.Response:
        headers = self._build_headers()
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                    stream=stream,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt < self.max_retries:
                    self._sleep_fn(self._retry_delay(attempt))
                    continue
                raise ProviderError(f"HTTP request failed: {exc}") from exc
            except requests.RequestException as exc:
                raise ProviderError(f"HTTP request failed: {exc}") from exc

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self._retry_delay(attempt, response=response)
                response.close()
                self._sleep_fn(delay)
                continue

            try:
                self._raise_for_status(response)
            except ProviderError:
                response.close()
                raise
            return response

        raise ProviderError("HTTP request failed after exhausting retries.")

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        response = self._post_with_retry(
            endpoint,
            self._build_payload(messages, tools=tools, stream=False),
            stream=False,
        )

        try:
            try:
                data = response.json()
            except ValueError as exc:
                raise ProviderError(f"Invalid JSON response: {response.text}") from exc

            choices = data.get("choices")
            if not choices:
                raise ProviderError(f"API returned no choices: {response.text}")

            choice = choices[0].get("message", {})
            text_content = choice.get("content")
            tool_calls = _parse_tool_calls(choice.get("tool_calls", []))
            usage = _parse_usage(data.get("usage"))
            return LLMResponse(text=text_content, tool_calls=tool_calls, usage=usage)
        finally:
            response.close()

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.base_url}/chat/completions"
        try:
            response = self._post_with_retry(
                endpoint,
                self._build_payload(messages, tools=tools, stream=True),
                stream=True,
            )
        except ProviderError as exc:
            err_lower = str(exc).lower()
            if self._include_stream_options and "(400)" in err_lower and "stream_options" in err_lower:
                self._include_stream_options = False
                response = self._post_with_retry(
                    endpoint,
                    self._build_payload(messages, tools=tools, stream=True),
                    stream=True,
                )
            else:
                raise

        text_parts: list[str] = []
        accumulated_calls: dict[int, dict[str, Any]] = {}
        final_usage: TokenUsage | None = None

        try:
            for raw_line in response.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                decoded = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
                line = decoded.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    continue

                chunk_usage = _parse_usage(chunk.get("usage"))
                if chunk_usage is not None:
                    final_usage = chunk_usage

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                content_piece = delta.get("content")
                if isinstance(content_piece, str) and content_piece:
                    text_parts.append(content_piece)
                    if on_token is not None:
                        on_token(content_piece)

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    slot = accumulated_calls.setdefault(
                        idx,
                        {"id": None, "function": {"name": "", "arguments": ""}},
                    )
                    if tc_delta.get("id"):
                        slot["id"] = tc_delta["id"]
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])
        finally:
            response.close()

        full_text = "".join(text_parts) if text_parts else None
        ordered_raw_calls = [accumulated_calls[k] for k in sorted(accumulated_calls)]
        tool_calls = _parse_tool_calls(ordered_raw_calls)
        return LLMResponse(text=full_text, tool_calls=tool_calls, usage=final_usage)
