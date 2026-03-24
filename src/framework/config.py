"""Framework configuration loaded from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class FrameworkSettings(BaseSettings):
    """Global settings — override via env vars or .env file."""

    model_config = {"env_prefix": "LAGF_"}

    openai_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    log_level: str = "INFO"
    checkpoint_dir: str = "./checkpoints"
    max_agent_steps: int = 25
    host: str = "0.0.0.0"
    port: int = 8000


settings = FrameworkSettings()
