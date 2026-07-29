"""
Configuration management using Pydantic Settings.
Loads from environment variables and .env file.
"""

from functools import lru_cache
from typing import Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation."""

    # Backend selection: "local" runs fully offline (sentence-transformers + in-memory
    # vector store); "cohere"/"pinecone" require API keys.
    EMBEDDING_BACKEND: str = Field(
        default="local", description="Embedding backend: 'local' or 'cohere'"
    )
    VECTOR_BACKEND: str = Field(
        default="local", description="Vector store backend: 'local' or 'pinecone'"
    )
    RERANK_BACKEND: str = Field(
        default="local", description="Rerank backend: 'local', 'cohere', or 'none'"
    )

    # Local model configuration (multilingual — handles Korean/English)
    LOCAL_EMBED_MODEL: str = Field(
        default="intfloat/multilingual-e5-small",
        description="sentence-transformers embedding model",
    )
    LOCAL_RERANK_MODEL: str = Field(
        default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        description="sentence-transformers cross-encoder rerank model",
    )

    # Cohere Configuration (optional — only needed when EMBEDDING_BACKEND="cohere")
    COHERE_API_KEY: Optional[SecretStr] = Field(default=None, description="Cohere API key")
    COHERE_EMBED_MODEL: str = Field(
        default="embed-multilingual-v3.0", description="Cohere embedding model"
    )
    COHERE_RERANK_MODEL: str = Field(
        default="rerank-v3.5", description="Cohere rerank model"
    )

    # Pinecone Configuration (optional — only needed when VECTOR_BACKEND="pinecone")
    PINECONE_API_KEY: Optional[SecretStr] = Field(default=None, description="Pinecone API key")
    PINECONE_ENVIRONMENT: str = Field(
        default="us-east-1", description="Pinecone environment/region"
    )
    PINECONE_INDEX_NAME: str = Field(
        default="cse-scanner", description="Pinecone index name"
    )

    # Scanner Configuration
    DUPLICATE_THRESHOLD: float = Field(
        default=0.92, ge=0.5, le=1.0, description="Cosine similarity threshold for duplicates"
    )
    THRESHOLD_MODE: str = Field(
        default="static",
        description=(
            "Duplicate threshold mode: 'static' (fixed/model-calibrated cutoff) "
            "or 'dynamic' (per-scan KDE-valley estimate from the similarity "
            "distribution, falling back to the static value when the "
            "distribution is not bimodal)"
        ),
    )
    MIN_SENTENCE_LENGTH: int = Field(
        default=10, ge=1, description="Minimum sentence length in characters"
    )
    MAX_SENTENCE_LENGTH: int = Field(
        default=2000, ge=100, description="Maximum sentence length in characters"
    )
    BATCH_SIZE: int = Field(
        default=96, ge=1, le=96, description="Batch size for embedding API calls"
    )

    # Evaluation Configuration
    TOP_K: int = Field(default=10, ge=1, le=100, description="Top-K for retrieval evaluation")
    EMBED_DIMENSION: int = Field(default=1024, description="Embedding dimension")

    # Logging Configuration
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of {valid_levels}")
        return v.upper()

    @field_validator("EMBED_DIMENSION")
    @classmethod
    def validate_embed_dimension(cls, v: int) -> int:
        valid_dimensions = [256, 384, 512, 768, 1024]
        if v not in valid_dimensions:
            raise ValueError(f"EMBED_DIMENSION must be one of {valid_dimensions}")
        return v

    @field_validator("THRESHOLD_MODE")
    @classmethod
    def validate_threshold_mode(cls, v: str) -> str:
        if v not in ("static", "dynamic"):
            raise ValueError("THRESHOLD_MODE must be 'static' or 'dynamic'")
        return v

    @field_validator("EMBEDDING_BACKEND")
    @classmethod
    def validate_embedding_backend(cls, v: str) -> str:
        if v not in ("local", "cohere"):
            raise ValueError("EMBEDDING_BACKEND must be 'local' or 'cohere'")
        return v

    @field_validator("VECTOR_BACKEND")
    @classmethod
    def validate_vector_backend(cls, v: str) -> str:
        if v not in ("local", "pinecone"):
            raise ValueError("VECTOR_BACKEND must be 'local' or 'pinecone'")
        return v

    @field_validator("RERANK_BACKEND")
    @classmethod
    def validate_rerank_backend(cls, v: str) -> str:
        if v not in ("local", "cohere", "none"):
            raise ValueError("RERANK_BACKEND must be 'local', 'cohere', or 'none'")
        return v


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def validate_api_keys() -> tuple[bool, bool]:
    """
    Validate API keys are present and functional.

    Returns:
        Tuple of (cohere_valid, pinecone_valid)
    """
    import logging

    logger = logging.getLogger("config.settings")

    settings = get_settings()
    cohere_valid = False
    pinecone_valid = False

    # Test Cohere (only if a key is configured)
    if settings.COHERE_API_KEY is not None:
        try:
            import cohere

            client = cohere.Client(api_key=settings.COHERE_API_KEY.get_secret_value())
            client.embed(
                texts=["test"],
                model=settings.COHERE_EMBED_MODEL,
                input_type="search_document",
            )
            cohere_valid = True
        except Exception as e:
            logger.warning(f"Cohere API key validation failed: {e}")

    # Test Pinecone (only if a key is configured)
    if settings.PINECONE_API_KEY is not None:
        try:
            from pinecone import Pinecone

            pc = Pinecone(api_key=settings.PINECONE_API_KEY.get_secret_value())
            pc.list_indexes()
            pinecone_valid = True
        except Exception as e:
            logger.warning(f"Pinecone API key validation failed: {e}")

    return cohere_valid, pinecone_valid
