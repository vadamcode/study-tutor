from __future__ import annotations

import json
import re
import time
from typing import Callable, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel, ValidationError

from . import observability as obs
from .config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)
_factory: Callable[..., BaseChatModel] | None = None
_settings: Settings | None = None


def configure(settings: Settings) -> None:
    """Called by TutorApp so every agent uses the app's settings (profile, URL, models)."""
    global _settings
    _settings = settings


def set_llm_factory(factory: Callable[..., BaseChatModel] | None) -> None:
    """Tests and offline evals inject a fake model here."""
    global _factory
    _factory = factory


def get_llm(agent: str, tier: str | None = None, json_schema: dict | None = None,
            settings: Settings | None = None) -> tuple[BaseChatModel, str]:
    s = settings or _settings or get_settings()
    tier = tier or s.tier_for(agent)
    t = s.tiers[tier]
    if _factory is not None:
        return _factory(agent=agent, tier=tier, model=t.model, json_schema=json_schema), t.model
    from langchain_ollama import ChatOllama

    kwargs = dict(model=t.model, base_url=s.ollama_base_url, temperature=t.temperature,
                  num_predict=t.num_predict, num_ctx=s.num_ctx, keep_alive=s.keep_alive,
                  tags=[f"agent:{agent}", f"tier:{tier}"],
                  metadata={"agent": agent, "tier": tier, "model": t.model})
    if t.think is not None:
        kwargs["reasoning"] = t.think
    if json_schema is not None:
        kwargs["format"] = json_schema  # Ollama constrained decoding: output must match schema
    return ChatOllama(**kwargs), t.model


def invoke(llm: BaseChatModel, messages: list[BaseMessage], agent: str, model: str) -> AIMessage:
    start = time.perf_counter()
    try:
        out = llm.invoke(messages)
    except Exception:
        obs.record_llm(agent, model, time.perf_counter() - start, None, ok=False)
        raise
    obs.record_llm(agent, model, time.perf_counter() - start, getattr(out, "usage_metadata", None))
    return out


def call_text(agent: str, messages: list[BaseMessage], tier: str | None = None) -> tuple[str, str]:
    llm, model = get_llm(agent, tier)
    out = invoke(llm, messages, agent, model)
    return strip_think(_text(out)), model


def call_structured(agent: str, schema: type[T], messages: list[BaseMessage], tier: str | None = None,
                    default: T | None = None, retries: int = 1) -> T:
    """JSON output constrained by the schema; one retry, then a safe default."""
    llm, model = get_llm(agent, tier, json_schema=schema.model_json_schema())
    last_err = None
    for _ in range(retries + 1):
        try:
            out = invoke(llm, messages, agent, model)
            return schema.model_validate(parse_json(_text(out)))
        except (ValidationError, ValueError) as e:
            last_err = e
            obs.JSON_FAILURES.labels(agent, model).inc()
    obs.event("structured_output_fallback", agent=agent, model=model, error=str(last_err)[:300])
    if default is not None:
        return default
    raise ValueError(f"{agent}: could not parse structured output: {last_err}")


def _text(msg: AIMessage) -> str:
    c = msg.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c or ""


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text: str) -> dict:
    text = strip_think(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError(f"no JSON object in: {text[:200]}")
        return json.loads(m.group(0))
