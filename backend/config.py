"""Environment configuration and provider settings."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _clean_secret(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value.startswith("your_") and value.endswith("_here"):
        return ""
    return value


def _parse_origins(raw_origins: str) -> list[str]:
    origins = [
        origin.strip().rstrip("/") if origin.strip() != "*" else "*"
        for origin in raw_origins.split(",")
        if origin.strip()
    ]
    return origins or ["http://127.0.0.1:8000", "http://localhost:8000"]


def _parse_bool(raw_value: str, default: bool) -> bool:
    cleaned = raw_value.strip().lower()
    if not cleaned:
        return default
    return cleaned in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5500,http://127.0.0.1:5500,http://localhost:8000,http://127.0.0.1:8000",
            )
        )
    )
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    )

    # Chunking parameters (~1000 tokens with 12% overlap)
    chunk_size_tokens: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE_TOKENS", "1000"))
    )
    chunk_overlap_tokens: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_TOKENS", "120"))
    )

    # Embedding provider (Google Gemini)
    gemini_api_key: str = field(default_factory=lambda: _clean_secret("GEMINI_API_KEY"))
    gemini_embedding_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    )
    embedding_dimensions: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
    )

    # Hosted vector database (Pinecone or Qdrant Cloud)
    vector_db_provider: str = field(
        default_factory=lambda: os.getenv("VECTOR_DB_PROVIDER", "auto").strip().lower()
    )
    pinecone_api_key: str = field(default_factory=lambda: _clean_secret("PINECONE_API_KEY"))
    pinecone_index_name: str = field(
        default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "mini-rag-chunks").strip()
    )
    pinecone_cloud: str = field(
        default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws").strip()
    )
    pinecone_region: str = field(
        default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1").strip()
    )

    qdrant_url: str = field(default_factory=lambda: _clean_secret("QDRANT_URL"))
    qdrant_api_key: str = field(default_factory=lambda: _clean_secret("QDRANT_API_KEY"))
    qdrant_collection_name: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "mini_rag_chunks").strip()
    )

    # Retrieval and Reranking
    retrieval_top_k: int = field(
        default_factory=lambda: int(os.getenv("RETRIEVAL_TOP_K", "10"))
    )
    rerank_top_n: int = field(
        default_factory=lambda: int(os.getenv("RERANK_TOP_N", "4"))
    )
    cohere_api_key: str = field(default_factory=lambda: _clean_secret("COHERE_API_KEY"))
    cohere_rerank_model: str = field(
        default_factory=lambda: os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5").strip()
    )
    allow_rerank_fallback: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ALLOW_RERANK_FALLBACK", "true"), True)
    )

    # LLM answer generation (Groq primary or Gemini fallback)
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower()
    )
    groq_api_key: str = field(default_factory=lambda: _clean_secret("GROQ_API_KEY"))
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    )
    gemini_llm_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash").strip()
    )


settings = Settings()
