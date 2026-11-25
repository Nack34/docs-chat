from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # PostgreSQL with the pgvector extension. Leave empty to use the in-memory store (dev/tests).
    database_url: str = ""

    # "local" works offline (hashed n-gram vectors); "openai" uses text-embedding-3-small.
    embeddings: str = "local"
    # "anthropic", "openai" or "none" (extractive answers, no LLM).
    llm_provider: str = "none"
    llm_model: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 5
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
