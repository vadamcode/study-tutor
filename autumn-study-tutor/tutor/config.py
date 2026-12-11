"""Settings: model profile YAML + environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


@dataclass
class Tier:
    model: str
    temperature: float = 0.2
    num_predict: int = 512
    think: bool | None = None


@dataclass
class Settings:
    profile: str
    ollama_base_url: str
    num_ctx: int
    keep_alive: str
    tiers: dict[str, Tier]
    agent_tiers: dict[str, str]
    data_dir: Path
    materials_dir: Path
    verify_mode: str          # always | smart | off
    navigator: str            # llm | bm25
    max_revisions: int = 1
    history_window: int = 6
    summarize_after: int = 14
    context_char_budget: int = 4500
    max_tool_steps: int = 2
    metrics_port: int = 9464
    otel_endpoint: str | None = None

    def tier_for(self, agent: str) -> str:
        return self.agent_tiers.get(agent, "fast")

    def model_for(self, agent: str) -> str:
        return self.tiers[self.tier_for(agent)].model


def load_settings(profile: str | None = None) -> Settings:
    _load_dotenv()
    profile = profile or os.getenv("TUTOR_PROFILE", "standard")
    path = ROOT / "config" / f"models.{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown profile '{profile}': {path} not found")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tiers = {name: Tier(**cfg) for name, cfg in raw["tiers"].items()}
    for name, tier in tiers.items():  # TUTOR_MODEL_FAST=... overrides
        override = os.getenv(f"TUTOR_MODEL_{name.upper()}")
        if override:
            tier.model = override
    data_dir = Path(os.getenv("TUTOR_DATA_DIR", ROOT / "data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        profile=profile,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", raw.get("ollama_base_url", "http://localhost:11434")),
        num_ctx=int(raw.get("num_ctx", 4096)),
        keep_alive=str(raw.get("keep_alive", "30m")),
        tiers=tiers,
        agent_tiers=raw["agents"],
        data_dir=data_dir,
        materials_dir=Path(os.getenv("TUTOR_MATERIALS_DIR", ROOT / "materials")).resolve(),
        verify_mode=os.getenv("TUTOR_VERIFY_MODE", "smart"),
        navigator=os.getenv("TUTOR_NAVIGATOR", "llm"),
        metrics_port=int(os.getenv("METRICS_PORT", "9464")),
        otel_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
