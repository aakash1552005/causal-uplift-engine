"""FastAPI configuration settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAUSAL_ENGINE_", extra="ignore")

    app_name: str = "Causal Uplift & Experimentation Engine API"
    app_version: str = "0.1.0"
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]


settings = Settings()
