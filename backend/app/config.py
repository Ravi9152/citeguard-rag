"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CiteGuard RAG"
    environment: Literal["development", "production", "test"] = "development"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Storage paths
    data_dir: Path = Field(default=Path("/tmp/citeguard_data"))
    sample_docs_dir: Path = Field(default=Path("../sample_docs"))
    auto_seed: bool = True

    # Vector DB (Qdrant) — falls back to local disk/memory if URL is empty or "memory"
    qdrant_url: str = "memory"
    qdrant_collection: str = "citeguard_chunks"
    qdrant_api_key: str = ""

    # Redis semantic cache — falls back to in-memory cache if URL is empty or "memory"
    redis_url: str = "memory"
    cache_similarity_threshold: float = 0.78
    cache_ttl_seconds: int = 86400  # 24 hours
    cache_enabled: bool = True

    # Provider selection: "auto" selects real provider if key exists, else "local"
    llm_provider: Literal["auto", "local", "openai", "gemini", "groq"] = "auto"
    embedding_provider: Literal["auto", "local", "openai", "gemini", "fastembed"] = "auto"

    # API Keys (optional — project works 100% deterministically without them)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "text-embedding-004"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Retrieval & Chunking parameters
    chunk_size: int = 1050
    chunk_overlap: int = 180
    top_k_dense: int = 10
    top_k_bm25: int = 10
    top_k_final: int = 5
    rrf_k: int = 60
    rrf_weight_dense: float = 0.55
    rrf_weight_bm25: float = 0.45

    # Demo protection (prevents visitors from wiping seeded Demo Pack PDFs in public production)
    protect_demo_docs: bool = True

    # Self-Corrective LangGraph Guardrails
    max_retries: int = 2
    relevance_threshold: float = 0.42
    min_relevant_chunks: int = 1
    grounding_threshold: float = 0.36

    # Token pricing baseline ($ per 1M tokens, modeled on gpt-4o-mini for cost metrics)
    input_cost_per_million: float = 0.15
    output_cost_per_million: float = 0.60

    @property
    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        if self.groq_api_key:
            return "groq"
        return "local"

    @property
    def resolved_embedding_provider(self) -> str:
        if self.embedding_provider != "auto":
            return self.embedding_provider
        if self.openai_api_key:
            return "openai"
        if self.gemini_api_key:
            return "gemini"
        return "local"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
