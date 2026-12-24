"""Typed configuration read from environment variables or a local ``.env`` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every value has a default except the optional Finnhub key."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
    )

    ollama_url: str = Field("http://127.0.0.1:11434", alias="OLLAMA_URL")
    ollama_model: str = Field("qwen3.5:9b", alias="OLLAMA_MODEL")
    ollama_connect_timeout: float = Field(5.0, gt=0, alias="OLLAMA_CONNECT_TIMEOUT")
    ollama_read_timeout: float = Field(120.0, gt=0, alias="OLLAMA_READ_TIMEOUT")
    ollama_context_tokens: int = Field(16384, ge=2048, alias="OLLAMA_CONTEXT_TOKENS")
    max_output_tokens: int = Field(1500, ge=64, alias="FINQA_MAX_OUTPUT_TOKENS")

    finnhub_api_key: SecretStr | None = Field(None, alias="FINNHUB_API_KEY")
    finnhub_timeout: float = Field(5.0, gt=0, alias="FINNHUB_TIMEOUT")

    data_dir: Path = Field(Path("data"), alias="FINQA_DATA_DIR")
    embedding_model: str = Field("BAAI/bge-small-en-v1.5", alias="FINQA_EMBEDDING_MODEL")
    retrieved_pages: int = Field(3, ge=1, le=10, alias="FINQA_RETRIEVED_PAGES")

    @field_validator("ollama_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
