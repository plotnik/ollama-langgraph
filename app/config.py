from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "LangGraph Ollama Chat API"
    ollama_base_url: str = Field(default="http://192.168.1.188:11434")
    ollama_model: str = Field(default="gemma4:e4b")
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    chat_system_prompt: str = Field(default="You are a helpful assistant.")
    memory_max_messages: int = Field(default=30, ge=2)


@lru_cache
def get_settings() -> Settings:
    return Settings()
