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

    # --- Internal service auth --------------------------------------------
    internal_service_token: SecretStr | None = None
    backend_base_url: str = "http://localhost:5000"

    # --- S3-compatible object storage -------------------------------------
    s3_endpoint_url: str | None = None
    s3_bucket_name: str | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    s3_region: str | None = None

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
