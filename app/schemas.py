from pydantic import BaseModel, Field
from typing import Optional

class RunRequest(BaseModel):
    platforms: list[str] = Field(default_factory=lambda: ["ollama"])
    prompt: str = Field(min_length=1, max_length=20000)
    max_tokens: int = Field(default=128, ge=1, le=8192)
    requests: int = Field(default=10, ge=1, le=10000)
    concurrency: int = Field(default=1, ge=1, le=256)
    warmup_requests: int = Field(default=1, ge=0, le=100)
    timeout_seconds: int = Field(default=180, ge=5, le=3600)
    temperature: float = Field(default=0.0, ge=0, le=2)
    stream: bool = True

class PlatformUpdate(BaseModel):
    base_url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None
    enabled: Optional[bool] = None
