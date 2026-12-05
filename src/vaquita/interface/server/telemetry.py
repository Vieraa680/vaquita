from typing import Any

from vaquita.core.agent import VaquitaAgent
from vaquita.core.providers import TokenUsage
from vaquita.core.router import IntentRoute


def format_intent_data(route: IntentRoute | None) -> dict[str, Any]:
    return {
        "label": route.intent if route else "unknown",
        "confidence": route.confidence if route else 0.0,
        "is_confident": route.is_confident if route else False,
    }


def extract_turn_telemetry(agent: VaquitaAgent) -> tuple[TokenUsage, float]:
    raw_usage = getattr(agent, "last_turn_usage", None)
    usage = raw_usage if isinstance(raw_usage, TokenUsage) else TokenUsage()
    raw_latency = getattr(agent, "last_turn_latency_ms", 0.0)
    latency_ms = float(raw_latency) if isinstance(raw_latency, (int, float)) else 0.0
    return usage, latency_ms


def format_usage_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def normalize_session_id(raw: Any) -> str:
    if raw is None:
        return "default"
    cleaned = str(raw).strip()[:64]
    return cleaned or "default"


def close_resource(resource: object | None, seen: set[int] | None = None) -> None:
    if resource is None:
        return
    if seen is not None:
        rid = id(resource)
        if rid in seen:
            return
        seen.add(rid)
    close_fn = getattr(resource, "close", None)
    if callable(close_fn):
        close_fn()


def close_agent_provider(agent: object | None, seen: set[int] | None = None) -> None:
    if agent is None:
        return
    close_resource(getattr(agent, "provider", None), seen=seen)
    tools_map = getattr(agent, "_tools_map", None)
    if isinstance(tools_map, dict):
        for tool in tools_map.values():
            close_resource(tool, seen=seen)
