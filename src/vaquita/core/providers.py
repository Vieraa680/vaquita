from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Message:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    raw_content: Any = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True)
class LLMResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_content: Any = None
    usage: TokenUsage | None = None


class ProviderError(Exception):
    """Base exception for provider-level failures."""


class ProviderAuthError(ProviderError):
    """Raised when authentication credentials are missing or invalid."""


@runtime_checkable
class BaseLLMProvider(Protocol):
    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse: ...


@runtime_checkable
class StreamingLLMProvider(Protocol):
    def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...


class FallbackProvider:
    """Composite LLM provider that falls back to a secondary strategy on ProviderError."""

    def __init__(
        self,
        primary: BaseLLMProvider,
        fallback: BaseLLMProvider,
        on_fallback: Callable[[Exception], None] | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self._on_fallback = on_fallback

    def close(self) -> None:
        for provider in (self.primary, self.fallback):
            close_fn = getattr(provider, "close", None)
            if callable(close_fn):
                close_fn()

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        try:
            return self.primary.generate(messages, tools=tools)
        except ProviderError as exc:
            if self._on_fallback is not None:
                self._on_fallback(exc)
            return self.fallback.generate(messages, tools=tools)

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        emitted = False

        def guarded_on_token(token: str) -> None:
            nonlocal emitted
            emitted = True
            if on_token is not None:
                on_token(token)

        try:
            if isinstance(self.primary, StreamingLLMProvider):
                return self.primary.generate_stream(
                    messages,
                    tools=tools,
                    on_token=guarded_on_token if on_token is not None else None,
                )
            response = self.primary.generate(messages, tools=tools)
            if on_token is not None and response.text and not response.tool_calls:
                guarded_on_token(response.text)
            return response
        except ProviderError as exc:
            if emitted:
                raise
            if self._on_fallback is not None:
                self._on_fallback(exc)
            if isinstance(self.fallback, StreamingLLMProvider):
                return self.fallback.generate_stream(
                    messages,
                    tools=tools,
                    on_token=on_token,
                )
            fallback_resp = self.fallback.generate(messages, tools=tools)
            if on_token is not None and fallback_resp.text and not fallback_resp.tool_calls:
                on_token(fallback_resp.text)
            return fallback_resp
