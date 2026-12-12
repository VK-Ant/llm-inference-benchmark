from __future__ import annotations
import os
from pathlib import Path
import yaml

DEFAULTS = {
    "ollama": {"enabled": True, "base_url": "http://localhost:11434", "model": "qwen2.5:1.5b", "api_key": "", "kind": "openai_compatible"},
    "vllm": {"enabled": True, "base_url": "http://localhost:8000", "model": "Qwen/Qwen2.5-1.5B-Instruct", "api_key": "", "kind": "openai_compatible"},
    "sglang": {"enabled": True, "base_url": "http://localhost:30000", "model": "Qwen/Qwen2.5-1.5B-Instruct", "api_key": "", "kind": "openai_compatible"},
    "llm-d": {"enabled": False, "base_url": "http://localhost:8081", "model": "Qwen/Qwen2.5-1.5B-Instruct", "api_key": "", "kind": "openai_compatible"},
}

ROOT = Path(__file__).resolve().parent.parent

def load_platforms() -> dict:
    path = Path(os.getenv("BENCHMARK_CONFIG", ROOT / "config" / "platforms.yaml"))
    if not path.exists():
        path = ROOT / "config" / "platforms.example.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    configured = data.get("platforms", {})
    result = {name: {**cfg, **configured.get(name, {})} for name, cfg in DEFAULTS.items()}
    return result
