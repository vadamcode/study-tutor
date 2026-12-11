from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from .config import Settings

LAT_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300)

TURNS = Counter("tutor_turns_total", "Learner turns handled", ["intent", "route_source"])
TURN_LATENCY = Histogram("tutor_turn_latency_seconds", "End-to-end turn latency", ["intent"], buckets=LAT_BUCKETS)
LLM_CALLS = Counter("tutor_llm_calls_total", "LLM calls", ["agent", "model", "status"])
LLM_LATENCY = Histogram("tutor_llm_latency_seconds", "LLM call latency", ["agent", "model"], buckets=LAT_BUCKETS)
TOKENS = Counter("tutor_llm_tokens_total", "Tokens processed", ["model", "direction"])
COMPUTE_COST = Counter("tutor_compute_cost_units_total",
                       "Local 'cost': tokens x billions of params (proxy for CPU-seconds/energy)", ["model"])
TOOL_CALLS = Counter("tutor_tool_calls_total", "Tool calls", ["tool", "status"])
VERDICTS = Counter("tutor_verifier_verdicts_total", "Verifier outcomes", ["verdict", "stage"])
REVISIONS = Counter("tutor_revisions_total", "Drafts sent back by the verifier", ["agent"])
JSON_FAILURES = Counter("tutor_structured_output_failures_total", "Unparseable structured outputs", ["agent", "model"])
ERRORS = Counter("tutor_errors_total", "Unhandled errors", ["where"])
FEEDBACK = Counter("tutor_feedback_total", "Learner thumbs up/down", ["rating"])
RETRIEVAL_HITS = Histogram("tutor_retrieval_sources", "Sources retrieved per turn", buckets=(0, 1, 2, 3, 4, 6))
OLLAMA_UP = Gauge("tutor_ollama_up", "1 if Ollama answered the last health check")
MASTERY = Gauge("tutor_mastery_avg", "Average mastery score across topics", ["user"])

log = logging.getLogger("tutor")
_started = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
                   "msg": record.getMessage()}
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def event(msg: str, **fields) -> None:
    """Structured log line: event("llm_call", agent="router", latency=1.2)."""
    log.info(msg, extra={"extra_fields": fields})


def model_size_b(model: str) -> float:
    """Rough parameter count (billions) from an Ollama tag, for the cost proxy."""
    import re
    m = re.search(r"(\d+(?:\.\d+)?)b", model.split(":")[-1].lower())
    if m:
        return float(m.group(1))
    return {"phi4-mini": 3.8, "gemma4:e2b": 2.0, "gemma4:e4b": 4.0}.get(model, 3.0)


def record_llm(agent: str, model: str, seconds: float, usage: dict | None, ok: bool = True) -> None:
    LLM_CALLS.labels(agent, model, "ok" if ok else "error").inc()
    LLM_LATENCY.labels(agent, model).observe(seconds)
    tin = tout = 0
    if usage:
        tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        TOKENS.labels(model, "input").inc(tin)
        TOKENS.labels(model, "output").inc(tout)
        COMPUTE_COST.labels(model).inc((tin + tout) * model_size_b(model) / 1000)
    event("llm_call", agent=agent, model=model, seconds=round(seconds, 2), ok=ok,
          tokens_in=tin, tokens_out=tout)


@contextmanager
def timer():
    t = time.perf_counter()
    box = {}
    yield box
    box["seconds"] = time.perf_counter() - t


def setup(settings: Settings, serve_metrics: bool = True) -> None:
    global _started
    if _started:
        return
    _started = True
    logdir = settings.data_dir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(logdir / "tutor.jsonl", encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    log.addHandler(fh)
    log.setLevel(logging.INFO)
    log.propagate = False
    if serve_metrics and settings.metrics_port:
        try:
            start_http_server(settings.metrics_port)
        except OSError as e:  # port busy (e.g. second process): keep going without metrics
            event("metrics_port_busy", port=settings.metrics_port, error=str(e))
    if settings.otel_endpoint:
        _setup_tracing(settings.otel_endpoint)


def _setup_tracing(endpoint: str) -> None:
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        event("tracing_disabled", reason="opentelemetry/openinference not installed")
        return
    provider = TracerProvider(resource=Resource.create({"service.name": "autumn-study-tutor",
                                                         "openinference.project.name": "autumn"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    LangChainInstrumentor().instrument(tracer_provider=provider)
    event("tracing_enabled", endpoint=endpoint)
