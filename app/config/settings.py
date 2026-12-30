"""Centralised, validated environment configuration.

Production fails closed: if a required value is missing or weak the process
refuses to start instead of running in a degraded / insecure state.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AppEnv = Literal["development", "test", "staging", "production"]
LLMProviderName = Literal["gemini"]

MIN_INTERNAL_TOKEN_LENGTH = 32
# Environments where the process must not start with missing configuration.
STRICT_ENVS: frozenset[str] = frozenset({"staging", "production"})


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application -------------------------------------------------------
    app_name: str = "RAGBOT_AI"
    app_env: AppEnv = "development"
    app_host: str = "0.0.0.0"  # noqa: S104 - container bind address
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # --- MongoDB Atlas -----------------------------------------------------
    mongodb_uri: SecretStr | None = None
    mongodb_db_name: str = "ragbot"
    mongodb_vector_index: str = "ragbot_vector_index"

    # --- Redis / Celery ----------------------------------------------------
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # --- LLM ---------------------------------------------------------------
    llm_provider: LLMProviderName = "gemini"
    gemini_api_key: SecretStr | None = None
    llm_model: str | None = None

    # --- Embeddings --------------------------------------------------------
    embedding_model: str | None = None
    embedding_dimension: int | None = Field(default=None, gt=0)
    embedding_provider: Literal["sentence-transformers"] = "sentence-transformers"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_device: str = "cpu"
    embedding_query_cache_size: int = Field(default=256, ge=0)

    # --- Internal service auth --------------------------------------------
    internal_service_token: SecretStr | None = None
    backend_base_url: str = "http://localhost:5000"

    # --- S3-compatible object storage -------------------------------------
    s3_endpoint_url: str | None = None
    s3_bucket_name: str | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    s3_region: str | None = None

    # --- Knowledge ingestion ----------------------------------------------
    crawl_allowed_domains: str | None = None  # global allowlist (comma separated); None = per-request only
    crawl_user_agent: str = "RAGBOT-Crawler/1.0"
    crawl_max_pages: int = Field(default=50, ge=1, le=5000)
    crawl_max_depth: int = Field(default=3, ge=0, le=10)
    crawl_max_redirects: int = Field(default=5, ge=0, le=10)
    crawl_timeout_seconds: float = Field(default=10.0, gt=0)
    crawl_max_page_bytes: int = Field(default=5_000_000, gt=0)
    crawl_delay_seconds: float = Field(default=0.0, ge=0)
    crawl_respect_robots: bool = True
    max_file_bytes: int = Field(default=20_000_000, gt=0)
    max_inline_bytes: int = Field(default=3_000_000, gt=0)
    max_pdf_pages: int = Field(default=500, gt=0)
    max_document_chars: int = Field(default=5_000_000, gt=0)

    # --- Chunking ----------------------------------------------------------
    chunk_max_tokens: int = Field(default=200, ge=16)
    chunk_overlap_tokens: int = Field(default=30, ge=0)
    chunk_min_tokens: int = Field(default=8, ge=1)

    # --- Retrieval ---------------------------------------------------------
    retrieval_top_k: int = Field(default=10, ge=1, le=50)
    retrieval_candidates: int = Field(default=40, ge=1, le=500)
    min_relevance_score: float = Field(default=0.30, ge=-1, le=1)  # cosine similarity
    min_evidence_chunks: int = Field(default=1, ge=1)
    lexical_search_index: str | None = None  # Atlas Search index name; None = vector-only
    reranker_model: str | None = None  # e.g. cross-encoder/ms-marco-MiniLM-L-6-v2; None = off
    verify_index_readiness: bool = True
    index_ready_timeout_seconds: float = Field(default=60.0, ge=0)
    knowledge_lock_wait_seconds: float = Field(default=180.0, ge=0)
    superseded_retention_seconds: int = Field(default=86400, ge=0)

    # --- Generation / learning --------------------------------------------
    llm_max_output_tokens: int = Field(default=700, gt=0)
    history_max_turns: int = Field(default=6, ge=0)
    insufficient_evidence_message: str = (
        "I don't have enough verified information in the knowledge base to answer that."
    )
    gap_similarity_threshold: float = Field(default=0.92, gt=0, le=1)

    # --- Jobs / versions ---------------------------------------------------
    dev_sync_ingestion: bool = False  # development only: run jobs inline without Celery
    ingestion_max_retries: int = Field(default=3, ge=0)
    knowledge_version_source: Literal["backend", "local"] = "backend"  # local = development only

    # --- Agentic runtime (Phase 3) ----------------------------------------
    agent_checkpointer: Literal["mongo", "memory"] = "mongo"  # memory = development/test only
    agent_checkpoint_retention_days: int = Field(default=30, ge=1, le=3650)
    agent_entitlement_source: Literal["backend", "allow_all"] = "backend"  # allow_all = development only
    agent_allow_real_side_effects: bool = False  # live CRM/email/REST calls stay off until explicitly enabled
    agent_local_deployment_runtime: bool = False  # development only: AI service may write `deployments`
    agent_api_allowed_hosts: str | None = None  # global allowlist for REST tools (comma separated)
    agent_max_steps_ceiling: int = Field(default=50, ge=1)
    agent_max_tool_calls_ceiling: int = Field(default=20, ge=0)
    agent_timeout_ceiling_seconds: int = Field(default=300, ge=1)
    agent_max_tokens_ceiling: int = Field(default=60_000, ge=1)
    agent_max_concurrent_runs_per_workspace: int = Field(default=10, ge=1)
    agent_max_clarification_rounds: int = Field(default=3, ge=1, le=10)
    agent_approval_ttl_seconds: int = Field(default=3600, ge=60)
    agent_stale_run_seconds: int = Field(default=600, ge=30)
    agent_lease_seconds: int = Field(default=600, ge=60)  # concurrency lease TTL; renewed at every node; effective TTL is >= timeout ceiling + 60
    agent_max_abandoned_tool_threads: int = Field(default=8, ge=1)  # blocked in-process tool threads we refuse to exceed

    # ------------------------------------------------------------------ #
    @field_validator("*", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        """`KEY=` in a .env file yields '' — treat it as unset."""
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @field_validator("mongodb_uri")
    @classmethod
    def _check_mongo_scheme(cls, value: SecretStr | None) -> SecretStr | None:
        if value and not value.get_secret_value().startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("MONGODB_URI must start with mongodb:// or mongodb+srv://")
        return value

    @model_validator(mode="after")
    def _fail_closed_when_strict(self) -> "Settings":
        if self.app_env not in STRICT_ENVS:
            return self
        if (
            self.dev_sync_ingestion
            or self.knowledge_version_source == "local"
            or self.agent_checkpointer == "memory"
            or self.agent_entitlement_source == "allow_all"
            or self.agent_local_deployment_runtime
        ):
            raise ConfigurationError(
                "DEV_SYNC_INGESTION, KNOWLEDGE_VERSION_SOURCE=local, AGENT_CHECKPOINTER=memory, "
                "AGENT_ENTITLEMENT_SOURCE=allow_all and AGENT_LOCAL_DEPLOYMENT_RUNTIME are development-only options"
            )
        problems = self.missing_required()
        token = self.internal_service_token
        if token and len(token.get_secret_value()) < MIN_INTERNAL_TOKEN_LENGTH:
            problems.append(f"INTERNAL_SERVICE_TOKEN (must be >= {MIN_INTERNAL_TOKEN_LENGTH} chars)")
        if problems:
            raise ConfigurationError(
                f"Invalid configuration for APP_ENV={self.app_env}: " + ", ".join(problems)
            )
        return self

    # ------------------------------------------------------------------ #
    def missing_required(self) -> list[str]:
        """Names of env vars that must be set in strict environments."""
        required: dict[str, Any] = {
            "MONGODB_URI": self.mongodb_uri,
            "INTERNAL_SERVICE_TOKEN": self.internal_service_token,
            "LLM_MODEL": self.llm_model,
            "EMBEDDING_MODEL": self.embedding_model,
            "EMBEDDING_DIMENSION": self.embedding_dimension,
            "S3_BUCKET_NAME": self.s3_bucket_name,
            "S3_ACCESS_KEY": self.s3_access_key,
            "S3_SECRET_KEY": self.s3_secret_key,
        }
        if self.llm_provider == "gemini":
            required["GEMINI_API_KEY"] = self.gemini_api_key
        return [name for name, value in required.items() if value is None]

    @property
    def embedding_model_name(self) -> str:
        return self.embedding_model or "sentence-transformers/all-MiniLM-L6-v2"

    @property
    def embedding_dim(self) -> int:
        return self.embedding_dimension or 384

    @property
    def crawl_global_allowlist(self) -> list[str]:
        raw = self.crawl_allowed_domains or ""
        return [d.strip().lower() for d in raw.split(",") if d.strip()]

    @property
    def agent_api_host_allowlist(self) -> list[str]:
        raw = self.agent_api_allowed_hosts or ""
        return [d.strip().lower() for d in raw.split(",") if d.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def docs_enabled(self) -> bool:
        """Swagger/ReDoc only for local development and tests."""
        return self.app_env in {"development", "test"}

    @property
    def s3_configured(self) -> bool:
        return bool(self.s3_bucket_name and self.s3_access_key and self.s3_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
